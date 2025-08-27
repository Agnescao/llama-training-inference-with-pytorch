class LLaMA:
    def __int__(self, model: Transformer, tokenizer: SentencePieceProcessor, model_args: ModelArgs) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_args = model_args

    @staticmethod
    def build(checkpoint_path: str, tokenizer_path: str, load_modle: bool, max_seq_len: int, max_batch_size:int, model_args: ModelArgs,
              device: str):  # checkpoint_path 存放下载模型路径
        prev_time = time.time()
        if load_modle:
            checkpoints = sorted(Path(checkpoint_path).glob("*.pth"))
            assert len(checkpoints["model"]) > 1, "模型文件不完整，请检查"
            print(f"加载模型文件 {(checkpoints[0])} 个模型文件")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            print(f"模型加载时间: {time.time() - prev_time:.2f}秒")

        if device == "cuda" and torch.cuda.is_available():
            torch.set_default_tensor_type(torch.cuda.FloatTensor)
        else:
            #device = "cpu"
            torch.set_default_tensor_type(torch.BFloat16Tensor)
        with open(Path(checkpoint_path) / "params.json", "r", encoding="utf-8") as f:
            config = json.load(f)

        model_args:ModelArgs= ModelArgs(
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            device=device,
            **config
        )
        # 加载分词器
        tokenizer = SentencePieceProcessor()
        tokenizer.Load(f"{tokenizer_path}/tokenizer.model")
        model_args.vocab_size = tokenizer.GetPieceSize()

        # 构建模型
        model = Transformer(model_args).to(device)

        if load_modle:
            #从checkpoint中删除 rope.freqs. 因为我们前面已经预先计算好了，不需要加载， 节省内存， 加快加载速度
            # ，之前通过precompute_theta_pos_frequencies 计算好了
            keys_to_remove = [key for key in checkpoint.keys() if fnmatch.fnmatch(key, 'rope.freqs*')]
            # 删除这些键
            del checkpoint["rope.freqs"]
            #load_state_dict 只能加载完全一样的模型， 如果有些参数名称不匹配会报错
            model.load_state_dict(checkpoint, strict=True)#  strict=False 忽略一些不匹配的参数
            print(f"模型加载时间: {time.time() - prev_time:.2f}秒")


        return LLaMA(model, tokenizer, model_args)
    def text_completion(self,prompts:list[str], max_new_tokens:int, temperature:float, top_k:int):

        batch_size = len(prompts)
        assert batch_size <= self.model_args.max_batch_size, f"批量大小不能超过{self.model_args.max_batch_size}"
        # 对输入文本进行分词
        input_ids = [self.tokenizer.EncodeAsIds(prompt) for prompt in prompts]
        # 计算输入文本的长度
        input_lens = [len(ids) for ids in input_ids]
        # 检查输入长度是否超过最大长度
        for l in input_lens:
            if l + max_new_tokens > self.model_args.max_seq_len:
                raise ValueError(f"输入长度加上生成长度不能超过{self.model_args.max_seq_len}, 当前输入长度为{l}")
        # 找到当前批次中最长的输入长度
        max_input_len = max(input_lens)
        # 创建一个张量来存放输入ID， 并进行padding
        input_tensor = torch.full((batch_size, max_input_len), self.tokenizer.pad_id(), dtype=torch.long,
                                  device=self.model_args.device)
        for i, ids in enumerate(input_ids):
            input_tensor[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)

        # 逐步生成新token
        generated_tokens = [[] for _ in range(batch_size)]
        with torch.no_grad():
            for step in range(max_new_tokens):
                # 每次只传入最后一个token
                current_input = input_tensor[:, -1:].contiguous()



class Transformer(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        assert args.vocab_size != -1, "必须设定词表大小"

        self.args = args
        self.vocab_size = args.vocab_size
        self.n_layers = args.n_layers
        self.n_heads = args.n_heads
        self.n_kv_heads = args.n_kv_heads
        # input embedding, training matrix vacab_size = row, dim =column
        self.token_embedding = nn.Embedding(args.vocab_size, args.dim)

        self.layers = nn.ModuleList()
        for _ in range(args.n_layers):
            # Encoderblock 是实现llama transformer block
            self.layers.append(EncoderBlock(args))

        self.norm = RMSNorm(args.dim, eps=args.norm_eps)
        # 给词表中每个词做一个映射， 转换成一个数量？
        self.output = nn.Linear(args.dim, self.vocab_size, bias=False)
        # 预先计算rope
        self.freqs_complex = precompute_theta_pos_frequencies(self.args.dim, self.args.n_heads,
                                                              self.args.max_seq_len * 2, device=args.device)

    def forward(self, tokens: torch.Tensor, start_pos: int):
        # 这里实现inference, 每次传入一个token , seq_len=1
        # token的形式（B, seq_len）?
        batch_size, seq_len = tokens.shape
        assert seq_len != -1, "每次只处理一个token"

        # (B,seq_len)->(B,seq_len_dim)
        h = self.token_embedding(tokens)
        # 获取 positional encoding 相关信息
        # 获取【start,start+seq_len]位置的（m, theta）
        freqs_complex = self.freqs_complex[start_pos, start_pos + seq_len]

        # 连续应用 encoder layers/ transformer blocker
        for layer in self.layers:
            h = layer(h, start_pos, freqs_complex)

        h = self.norm(h)
        output = self.output(h).float()
        return output

    # q,k,v 形状都是（B, seq_len, n_heads, head_dim)
    def apply_rope_to_qkv(self, q, k, v, freqs_complex):
        # q,k,v 的形状都是（B, seq_len, n_heads, head_dim)
        # freqs_complex 形状是(seq_len, head_dim/2)
        # 把freqs_complex 变成（1, seq_len,1, head_dim/2)
        freqs_complex = freqs_complex[None, :, None, :]

        # 把q,k,v 变成复数
        q_ = torch.view_as_complex(q.reshape(*q.shape[:-1], -1, 2))
        k_ = torch.view_as_complex(k.reshape(*k.shape[:-1], -1, 2))
        v_ = torch.view_as_complex(v.reshape(*v.shape[:-1], -1, 2))

        # 复数乘法
        q_out = torch.view_as_real(q_ * freqs_complex).flatten(-2)
        k_out = torch.view_as_real(k_ * freqs_complex).flatten(-2)
        v_out = torch.view_as_real(v_ * freqs_complex).flatten(-2)

        return q_out, k_out, v_out
