import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import fnmatch
from sentencepiece import SentencePieceProcessor


@dataclass  # 用来创建init class instance
class ModelArgs:
    dim: int = 4096
    n_layers: int = 32  # transformer block 堆叠快
    n_heads: int = 32  # GQA的 heads中的q 的数量
    n_kv_heads: Optional[int] = None

    vocab_size: Optional[int] = -1  # 加载分词器设置
    mutiple_of: int = 256  # FFN 网络中隐藏神经元个数
    ffn_dim_mutiplier: Optional[float] = None  # 当使用GQA之后， kv的数量减少， 但是增加ffn 中神经元数量
    norm_eps: float = 1e-5

    # 参数给kv cache 所用
    max_batch_size: Optional[int] = 32
    max_seq_len: int = 2048

    device: str = 'cpu'


def precompute_theta_pos_frequencies(head_dim, seq_len, theta, device):
    # 预先计算rope 中的m, theta
    assert head_dim % 2 == 0, "必须可以被2整除"
    # 构建theta 参数
    # 根据论文中的公式
    theta_numerator = torch.arange(0, head_dim, 2).float()
    # 10000^(2(i-1)/d))
    theta = 1.0 / (theta ** (theta_numerator / head_dim))

    # 构建m参数， 代表position
    m = torch.arange(seq_len).float().to(device)

    # m*theta, 两个序列内积，得到所有排列组合
    # 每一个position 都有一个theta*m

    freqs = torch.outer(theta, m).float()  # 得到一个矩阵

    # 极坐标计算复数
    freqs_complex = torch.polar(torch.ones_like(freqs), freqs)

    return theta, freqs_complex


class SelfAttention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        # MQH
        self.n_kv_heads = args.n_kv_heads if args.n_kv_heads is not None else args.n_heads
        self.n_heads_q = args.n_heads

        # 指明一个 query of head 对应多少个 repeated key/value of head
        self.n_req = self.n_heads_q // self.n_kv_heads

        # 4096/32=128
        self.head_dim = args.dim // args.n_heads_q

        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, args.n_kv_heads * self.head_dim, bias=False)

        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)

        self.cache_k = torch.zeros(args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim).to(
            args.device)
        self.cache_v = torch.zeros(args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim).to(
            args.device)
        self.cache_index = 0


def repeat_kv(x: torch.Tensor, n_req: int) -> torch.Tensor:
    batch_size, seq_len, = x.shape[0]
    if n_req == 1:
        # MHA
        return x
    else:
        return (x[:, :, None, :].expand(batch_size, -1, n_req, -1).reshape(x.shape[0], x.shape[1], -1, x.shape[3]))
    # k,v 形状是（B, seq_len, n_kv_heads, head_dim)
    batch_size, seq_len, _, _ = k.shape
    # (B, seq_len, n_kv_heads, n_req, head_dim)
    k = k.view(batch_size, seq_len, self.n_kv_heads, self.n_req, self.head_dim).expand(-1, -1, -1, self.n_req, -1)
    v = v.view(batch_size, seq_len, self.n_kv_heads, self.n_req, self.head_dim).expand(-1, -1, -1, self.n_req, -1)

    # (B, seq_len, n_heads_q, head_dim)
    k = k.reshape(batch_size, seq_len, self.n_heads_q, self.head_dim)
    v = v.reshape(batch_size, seq_len, self.n_heads_q, self.head_dim)
    return k, v


def forward(self, x: torch.Tensor, start_pos: int, freqs_complex: torch.Tensor):
    # x 形状是（B, seq_len, dim)
    batch_size, seq_len, _ = x.shape

    # 线性变换得到 q,k,v
    q = self.wq(x).view(batch_size, seq_len, self.n_heads_q, self.head_dim)
    k = self.wk(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
    v = self.wv(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim)

    # 应用rope
    q, k, v = Transformer.apply_rope_to_qkv(self, q, k, v, freqs_complex)

    # 把k,v 放入cache
    self.cache_k[:, start_pos:start_pos + seq_len, :, :] = k
    self.cache_v[:, start_pos:start_pos + seq_len, :, :] = v

    # 只取出到目前为止的k,v
    k = self.cache_k[:, :start_pos + seq_len, :, :]
    v = self.cache_v[:, :start_pos + seq_len, :, :]

    # (B,1,H_Q,H_DIM) @ (B,S,H_KV,H_DIM) -> (B,H_Q,1,S)
    q = q.transpose(1, 2)  # (B, H_Q, 1, H_DIM)
    k = k.transpose(1, 2)  # (B, H_KV, S, H_DIM)
    v = v.transpose(1, 2)  # (B, H_KV, S, H_DIM)

    # (B, H_Q, 1, H_DIM) @ (B, H_KV, head_dim, Seq_len_kv) -> (B, H_Q, 1, Seq_len_kv)
    scores = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
    scores = F.softmax(scores, dim=-1).type_as(q)  # 进行概率分布

    # (B, H_Q, 1, Seq_len_kv) @ (B, H_KV, Seq_len_kv, head_dim) -> (B, H_Q, 1, H_DIM)
    output = torch.matmul(scores, v)  # (B, H_Q, 1, H_DIM)
    # (B, H_Q, 1, H_DIM) -> (B, 1, H_Q, H_DIM) -> (B, 1, H_Q*H_DIM)
    output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)

    #
    # #计算注意力分数
    # attn_scores = torch.einsum('bthd,bshd->bhts',q,k) / (self.head_dim **0.5)
    # attn_probs = F.softmax(attn_scores,dim=-1)
    #
    # #计算注意力输出
    # attn_output = torch.einsum('bhts,bshd->bthd',attn_probs,v)
    #
    # #把重复的head 进行合并
    # attn_output = attn_output.reshape(batch_size,seq_len,self.n_heads_q,self.head_dim)
    # if self.n_req >1:
    #     attn_output = attn_output.view(batch_size,seq_len,self.n_kv_heads,self.n_req,self.head_dim).sum(dim=3)
    #
    # attn_output = attn_output.reshape(batch_size,seq_len,self.n_kv_heads * self.head_dim)
    #
    # output = self.wo(attn_output)

    return self.wo(output)


class FeedForward(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        ffn_dim = args.dim * 4  # 默认ffn 中神经元数量是 dim 的4倍,升维
        ffn_dim = int(2 * ffn_dim / 3)
        if args.ffn_dim_mutiplier is not None:
            ffn_dim = int(args.dim * args.ffn_dim_mutiplier)  # GQA 中ffn_dim 是dim 的2.5倍
            ffn_dim = (ffn_dim + args.mutiple_of - 1) // args.mutiple_of * args.mutiple_of
            # hidden size=7 mutiple=5 ， 找比7大的第一个5的倍数
            # （7+5-1）//5 *5 = 11//5 *5 =2*5=10
            hidden = args.mutiple_of * ((ffn_dim + args.mutiple_of - 1) // args.mutiple_of)  # 向上取整到256的倍数

        self.fc1 = nn.Linear(args.dim, ffn_dim, bias=False)  # 升维
        self.fc2 = nn.Linear(ffn_dim, args.dim, bias=False)  # 降维
        self.fc3 = nn.Linear(args.dim, ffn_dim, bias=False)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGlu 是swish激活函数 和GLU 函数的结合
        # SwiGLU(x) = x * swish(Wx + b)
        swish = F.silu(self.fc1(x))
        x_v = self.fc2(x)
        x = swish * x_v
        x = self.fc2

        # x = self.fc1(x)
        # x = self.activation(x)
        # x = self.fc2(x)
        return x


class EncoderBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.dim = args.dim  # 模型的隐藏维度 4096
        self.n_heads = args.n_heads  # GQA 中q 的数量 32
        self.n_kv_heads = args.n_kv_heads if args.n_kv_heads is not None else args.n_heads
        self.head_dim = args.dim // args.n_heads  # 每个head 的维度 128   4096/32=128
        assert self.head_dim * args.n_heads == args.dim, "dim 必须可以被 n_heads 整除"
        assert args.dim % self.n_kv_heads == 0, "dim 必须可以被 n_kv_heads 整除"
        self.kv_head_dim = args.dim // self.n_kv_heads
        self.attention = SelfAttention(args)
        self.feed.forward = FeedForward(args)

        # attention norm
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        # feed forward norm
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(self, x: torch.Tensor, start_pos: int, freqs_complex: torch.Tensor):
        h = self.attention.forward(self.attention_norm(x), start_pos, freqs_complex) + x
        out = self.feed.forward(self.ffn_norm(h)) + h
        return out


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


class RMSNorm(nn.Module):
    def __int__(self, dim: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        ##公式中的g 参数
        self.scale = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # x 形状是（B, seq_len, dim)
        # 计算均方根
        norm_x = x.norm(2, dim=-1, keepdim=True) * (x.shape[-1] ** -0.5)
        return x / (norm_x + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(x.float()) * self.scale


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

        # # 加载模型参数
        # state_dict = torch.load(f"{checkpoint_path}/consolidated.00.pth", map_location='cpu')
        # new_state_dict = {}
        # for k, v in state_dict.items():
        #     # 去掉 'model.' 前缀
        #     if k.startswith('model.'):
        #         k = k[len('model.'):]
        #     # 把 'layers.' 替换成 'layers.'
        #     k = k.replace('layers.', 'layers.')
        #     # 把 'input_layernorm.' 替换成 'norm.'
        #     k = k.replace('input_layernorm.', 'norm.')
        #     # 把 'post_attention_layernorm.' 替换成 'ffn_norm.'
        #     k = k.replace('post_attention_layernorm.', 'ffn_norm.')
        #     # 把 'mlp.c_fc.' 替换成 'feed_forward.fc1.'
        #     k = k.replace('mlp.c_fc.', 'feed_forward.fc1.')
        #     # 把 'mlp.c_proj.' 替换成 'feed_forward.fc2.'
        #     k = k.replace('mlp.c_proj.', 'feed_forward.fc2.')
        #     # 把 'attention.wq.' 替换成 'attention.wq.'
        #     k = k.replace('attention.wq.', 'attention.wq.')
        #     # 把 'attention.wk.' 替换成 'attention.wk.'
        #     k = k.replace('attention.wk.', 'attention.wk.')
        #     # 把 'attention.wv.' 替换成 'attention.wv.'
        #     k = k.replace('attention.wv.', 'attention.wv.')
        #     # 把 'attention.wo.' 替换成 'attention.wo.'
        #     k = k.replace('attention.wo.', 'attention.wo.')
        #
        #     new_state_dict[k] = v
        #
        # model.load_state_dict(new_state_dict, strict=False)
        #
        # model.eval()

        return LLaMA(model, tokenizer, model_args)
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LLaMA.build(
        checkpoint_path="./checkpoints",
        tokenizer_path="./tokenizer",
        load_modle=True,
        max_seq_len=2048,
        max_batch_size=1,
        model_args=ModelArgs(),
        device=device
    )
    model_args = ModelArgs(
        dim=4096,
        n_layers=32,
        n_heads=32,
        n_kv_heads=8,
        vocab_size=32000,
        max_seq_len=2048,
        max_batch_size=1,
        device=device
    )
    # model = Transformer(model_args).to(device)
    # tokens = torch.randint(0, 32000, (1, 1)).to(device)
    # output = model(tokens, start_pos=0)
    # print(output.shape)  # 应该是 (1, 1, 32000)
    print("模型前向计算成功")
