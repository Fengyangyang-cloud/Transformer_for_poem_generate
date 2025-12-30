import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
import re
import matplotlib.pyplot as plt
import matplotlib  # 新增：导入matplotlib核心模块，用于关闭警告
from typing import List, Tuple, Dict

# ====================== 优化：通用中文字体配置（解决字体找不到+关闭警告） ======================
def setup_matplotlib_chinese():
    """
    配置matplotlib支持中文显示（适配Windows/Mac/Linux，无需额外安装字体）
    1. 关闭字体查找冗余警告
    2. 优先使用系统自带默认中文字体
    3. 解决负号显示为方块问题
    """
    # 关闭字体查找失败的警告（避免刷屏）
    matplotlib.rcParams['font.sans-serif'] = [
        # Windows 优先
        'SimHei', 'Microsoft YaHei', 'FangSong', 'KaiTi',
        # Mac 优先
        'PingFang SC', 'Heiti SC', 'Songti SC',
        # Linux 优先（若已安装）
        'WenQuanYi Micro Hei', 'DejaVu Sans'
    ] + matplotlib.rcParams['font.sans-serif']
    
    # 解决负号显示为方块的问题
    plt.rcParams["axes.unicode_minus"] = False
    
    # 关闭字体查找警告（核心：避免输出大量findfont日志）
    import logging
    logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

# ====================== 1. 数据预处理模块（无修改） ======================
class PoemCorpusProcessor:
    """古诗词语料处理器，负责加载、构建词汇表、序列编码"""
    def __init__(self):
        self.char_to_idx: Dict[str, int] = {}  # 字→索引
        self.idx_to_char: Dict[int, str] = {}  # 索引→字
        self.vocab_size: int = 0  # 词汇表大小
        self.pad_token: str = "<PAD>"  # 填充标记（可选，这里语料规整，暂未启用）
        self.unk_token: str = "<UNK>"  # 未知字标记

    def load_and_preprocess_corpus(self, file_path: str) -> List[int]:
        """
        加载古诗词语料，预处理（仅保留汉字），并构建词汇表
        :param file_path: 语料文件路径（格式：每行可包含|分隔符，如 标题|诗词内容）
        :return: 编码后的整段语料序列（索引列表）
        """
        # 1. 读取语料并提取纯汉字
        poem_chars: List[str] = []
        pattern = re.compile(r'[^\u4e00-\u9fa5]')  # 仅匹配中文字符
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # 提取|分隔后的诗词内容（若有）
                if '|' in line:
                    content = line.split('|')[1].strip()
                else:
                    content = line
                # 移除非汉字字符，提取单个字
                pure_chars = pattern.sub('', content)
                if len(pure_chars) > 0:
                    poem_chars.extend(list(pure_chars))
        
        # 2. 构建词汇表（去重+添加特殊标记）
        unique_chars = sorted(list(set(poem_chars)))
        # 插入特殊标记到词汇表头部
        unique_chars = [self.pad_token, self.unk_token] + unique_chars
        self.char_to_idx = {char: idx for idx, char in enumerate(unique_chars)}
        self.idx_to_char = {idx: char for idx, char in enumerate(unique_chars)}
        self.vocab_size = len(unique_chars)
        
        # 3. 编码语料序列（将字转换为索引）
        encoded_corpus = [self.char_to_idx.get(char, self.char_to_idx[self.unk_token]) for char in poem_chars]
        
        return encoded_corpus

    def encode_text(self, text: str) -> List[int]:
        """将输入文本（提示词）编码为索引序列"""
        return [self.char_to_idx.get(char, self.char_to_idx[self.unk_token]) for char in text]

    def decode_sequence(self, sequence: List[int]) -> str:
        """将索引序列解码为文本"""
        return ''.join([self.idx_to_char.get(idx, self.unk_token) for idx in sequence])

def create_train_batches(
    encoded_corpus: List[int],
    batch_size: int,
    seq_len: int,
    device: torch.device
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """
    修复：创建正确的自回归批次（解决张量重塑整除问题+小数据集容错）
    返回：input_batches列表、target_batches列表（每个元素是一个批次）
    """
    total_len = len(encoded_corpus)
    if total_len <= seq_len + 1:  # 至少预留seq_len个输入+1个目标字符
        raise ValueError("语料长度过短，请补充更多数据或减小seq_len")
    
    # 修复核心：确保最终张量总元素数能被batch_size整除
    # 1. 计算单批次所需元素数（输入seq_len + 目标错位1位 → 每序列需seq_len+1个元素）
    elem_per_sequence = seq_len + 1
    # 2. 计算最大有效长度（能被 batch_size × elem_per_sequence 整除，且不超过总长度）
    max_valid_elem = (total_len // (batch_size * elem_per_sequence)) * (batch_size * elem_per_sequence)
    # 3. 若最大有效长度为0，降级为适配batch_size（优先保证能运行）
    if max_valid_elem == 0:
        max_valid_elem = (total_len // batch_size) * batch_size
        if max_valid_elem < batch_size * seq_len:
            raise ValueError("数据量过小，请减小batch_size（建议改为4或8）或seq_len（建议改为14）")
    
    # 4. 截取有效数据并转换为张量（预留目标错位的最后一个字符）
    valid_corpus = encoded_corpus[:max_valid_elem]
    corpus_tensor = torch.tensor(valid_corpus, dtype=torch.long)
    
    # 5. 重塑为 (batch_size, -1)（此时总元素数能被batch_size整除，不会报错）
    try:
        corpus_tensor = corpus_tensor.reshape(batch_size, -1)  # (batch_size, total_seq_len_per_batch)
    except RuntimeError as e:
        raise RuntimeError(f"重塑失败！建议减小batch_size，当前batch_size={batch_size}，总元素数={len(valid_corpus)}") from e
    
    input_batches = []
    target_batches = []
    # 6. 拆分序列，输入和目标错位1位（自回归核心逻辑不变）
    num_sequences = (corpus_tensor.size(1) - 1) // seq_len  # 减1避免目标序列越界
    for i in range(num_sequences):
        start = i * seq_len
        end = start + seq_len
        # 输入：当前序列（start到end）
        X = corpus_tensor[:, start:end].to(device)
        # 目标：下一个字符序列（start+1到end+1）
        Y = corpus_tensor[:, start+1:end+1].to(device)
        input_batches.append(X)
        target_batches.append(Y)
    
    if not input_batches:
        raise ValueError("未生成有效批次，请减小batch_size或seq_len")
    
    return input_batches, target_batches

# ====================== 2. Transformer 核心模块（无修改） ======================
class PositionalEncoding(nn.Module):
    """正弦余弦位置编码，为Transformer注入序列位置信息（Decoder必备）"""
    def __init__(self, embed_dim: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        # 构建位置编码矩阵 (max_len, embed_dim)
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        
        # 偶数位填充正弦，奇数位填充余弦
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 增加批次维度 (1, max_len, embed_dim)，方便广播
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入：x (batch_size, seq_len, embed_dim)
        输出：添加位置编码并dropout后的序列 (batch_size, seq_len, embed_dim)
        """
        x = x + self.pe[:, :x.size(1), :].to(x.device)
        return self.dropout(x)

def create_future_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    构建未来掩码（上三角矩阵），防止Decoder看到未来的字符（自回归核心）
    :param seq_len: 序列长度
    :param device: 计算设备
    :return: 掩码矩阵 (seq_len, seq_len)，上三角为1（被屏蔽），下三角和对角线为0（有效）
    """
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
    return mask.bool()  # 转换为布尔掩码，True表示屏蔽

class MultiHeadSelfAttention(nn.Module):
    """多头自注意力机制（Decoder-only专用，Q=K=V）"""
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim  # 嵌入维度
        self.num_heads = num_heads  # 头数
        self.head_dim = embed_dim // num_heads  # 每个头的维度
        
        # 断言：嵌入维度必须能被头数整除
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        # Q/K/V 线性变换层（共享权重，因为是自注意力）
        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3)
        # 输出线性变换层
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播：多头自注意力计算
        :param x: 输入序列 (batch_size, seq_len, embed_dim)
        :param mask: 未来掩码 (seq_len, seq_len)
        :return: 注意力输出 (batch_size, seq_len, embed_dim)
        """
        batch_size, seq_len, embed_dim = x.shape
        
        # 1. Q/K/V 线性变换并拆分多头 (batch_size, seq_len, 3*embed_dim) → (batch_size, seq_len, 3, num_heads, head_dim)
        qkv = self.qkv_proj(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch_size, num_heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]  # 拆分Q/K/V，每个形状 (batch_size, num_heads, seq_len, head_dim)
        
        # 2. 缩放点积注意力计算
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (batch_size, num_heads, seq_len, seq_len)
        
        # 3. 应用未来掩码（屏蔽未来字符）
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), -1e9)
        
        # 4. Softmax归一化+Dropout
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 5. 加权求和+拼接多头
        attn_output = torch.matmul(attn_weights, v)  # (batch_size, num_heads, seq_len, head_dim)
        attn_output = attn_output.permute(0, 2, 1, 3).reshape(batch_size, seq_len, embed_dim)  # 拼接多头
        
        # 6. 输出线性变换
        output = self.out_proj(attn_output)
        
        return output

class TransformerDecoderLayer(nn.Module):
    """单个Transformer Decoder层（掩码自注意力+前馈网络）"""
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        # 掩码多头自注意力
        self.self_attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim)
        )
        # 层归一化
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        # Dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播（残差连接+层归一化，Pre-Norm结构）
        :param x: 输入序列 (batch_size, seq_len, embed_dim)
        :param mask: 未来掩码 (seq_len, seq_len)
        :return: Decoder层输出 (batch_size, seq_len, embed_dim)
        """
        # 1. 掩码自注意力+残差连接
        attn_output = self.self_attn(x, mask)
        attn_output = self.dropout1(attn_output)
        x = self.norm1(x + attn_output)
        
        # 2. 前馈网络+残差连接
        ffn_output = self.ffn(x)
        ffn_output = self.dropout2(ffn_output)
        x = self.norm2(x + ffn_output)
        
        return x

class PoemTransformer(nn.Module):
    """纯Decoder-only Transformer古诗词生成模型（无LSTM兼容）"""
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        max_len: int = 5000
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_len = max_len
        
        # 1. 字嵌入层
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        # 2. 位置编码层
        self.pos_encoding = PositionalEncoding(embed_dim, dropout, max_len)
        # 3. 多层Decoder
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        # 4. 输出层（映射到词汇表）
        self.fc_out = nn.Linear(embed_dim, vocab_size)
        # 5. Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播（训练阶段）
        :param x: 输入序列 (batch_size, seq_len)
        :param mask: 未来掩码 (seq_len, seq_len)
        :return: 词汇表概率分布 (batch_size, seq_len, vocab_size)
        """
        # 1. 字嵌入+位置编码
        x = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        x = self.pos_encoding(x)
        x = self.dropout(x)
        
        # 2. 逐层通过Decoder
        for decoder_layer in self.decoder_layers:
            x = decoder_layer(x, mask)
        
        # 3. 输出层映射到词汇表
        logits = self.fc_out(x)  # (batch_size, seq_len, vocab_size)
        
        return logits

# ====================== 3. 古诗词续写生成模块（无修改） ======================
class PoemGenerator:
    """古诗词续写生成器，基于Transformer实现自回归束搜索"""
    def __init__(self, model: PoemTransformer, processor: PoemCorpusProcessor, device: torch.device):
        self.model = model
        self.processor = processor
        self.device = device
        self.model.eval()  # 生成阶段切换为评估模式

    def beam_search_generate(
        self,
        prompt: str,
        max_gen_len: int = 28,
        beam_width: int = 5,
        temperature: float = 0.8
    ) -> str:
        """
        束搜索续写古诗词（目标：生成完整七言绝句，28字=4句×7字）
        :param prompt: 提示词（如"月"、"明月"）
        :param max_gen_len: 最大生成长度（默认28字，七言绝句完整长度）
        :param beam_width: 束搜索宽度（越大生成质量越高，计算量越大）
        :param temperature: 温度系数（控制生成随机性，越小越确定）
        :return: 续写后的完整古诗词（格式化为七言绝句）
        """
        # 1. 预处理提示词（编码+转换为张量）
        prompt_encoded = self.processor.encode_text(prompt)
        if len(prompt_encoded) >= max_gen_len:
            return self._format_poem(self.processor.decode_sequence(prompt_encoded[:max_gen_len]))
        
        # 初始化束搜索：(当前序列, 累计概率)
        beams = [(prompt_encoded, 0.0)]
        # 2. 自回归生成（逐字续写，直到达到最大长度）
        for _ in range(max_gen_len - len(prompt_encoded)):
            new_beams = []
            for seq, seq_prob in beams:
                # 转换序列为张量 (1, seq_len)
                seq_tensor = torch.tensor([seq], dtype=torch.long, device=self.device)
                # 构建未来掩码
                seq_len = seq_tensor.size(1)
                mask = create_future_mask(seq_len, self.device)
                # 模型前向传播（无梯度计算）
                with torch.no_grad():
                    logits = self.model(seq_tensor, mask)  # (1, seq_len, vocab_size)
                    # 取最后一个字的logits，应用温度系数
                    last_logits = logits[:, -1, :] / temperature  # (1, vocab_size)
                    probs = F.softmax(last_logits, dim=-1)  # 转换为概率分布
                # 提取top-k（beam_width）候选字及其概率
                top_probs, top_indices = torch.topk(probs, beam_width, dim=-1)
                # 扩展新序列
                for i in range(beam_width):
                    new_idx = top_indices[0, i].item()
                    new_prob = seq_prob + torch.log(top_probs[0, i]).item()
                    new_seq = seq.copy()
                    new_seq.append(new_idx)
                    new_beams.append((new_seq, new_prob))
            # 筛选最优beam_width个序列（按累计概率排序）
            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:beam_width]
        # 3. 选择最优序列（概率最高）
        best_seq = beams[0][0]
        # 4. 解码并格式化为七言绝句
        poem_text = self.processor.decode_sequence(best_seq)
        formatted_poem = self._format_poem(poem_text)
        
        return formatted_poem

    def _format_poem(self, poem_text: str) -> str:
        """将生成的文本格式化为七言绝句（每句7字，添加标点）"""
        # 截取前28字（确保七言绝句长度）
        poem_chars = list(poem_text)[:28]
        if len(poem_chars) < 28:
            poem_chars += [''] * (28 - len(poem_chars))
        # 按每句7字切分
        lines = []
        for i in range(0, 28, 7):
            line = ''.join(poem_chars[i:i+7]).strip()
            lines.append(line)
        # 添加标点（1、3句用逗号，2、4句用句号）
        formatted_lines = []
        for idx, line in enumerate(lines[:4]):  # 确保仅4句
            if idx in [0, 2]:
                formatted_lines.append(f"{line}，")
            else:
                formatted_lines.append(f"{line}。")
        # 拼接为完整古诗词
        return '\n'.join(formatted_lines)

# ====================== 4. 训练模块（无修改，保留perplexity记录） ======================
def train_poem_transformer(
    model: PoemTransformer,
    processor: PoemCorpusProcessor,
    encoded_corpus: List[int],
    device: torch.device,
    batch_size: int = 16,
    seq_len: int = 28,
    num_epoches: int = 100,
    lr: float = 1e-4,
    weight_decay: float = 1e-6,
    step_size: int = 30,
    gamma: float = 0.85
) -> List[float]:
    perplexity_history = []
    
    # 修复：使用正确的批次（输入和目标错位）
    input_batches, target_batches = create_train_batches(encoded_corpus, batch_size, seq_len, device)
    total_batches = len(input_batches)
    if total_batches == 0:
        raise ValueError("批次数量为0，请调整batch_size或seq_len")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)
    
    print(f"开始训练Transformer模型，共{num_epoches}轮，{total_batches}批/轮（真实有效批次）")
    print(f"CPU训练预计时间：{total_batches * 1.5 * num_epoches / 3600:.1f}小时（每批次约1.5秒）")
    
    for epoch in range(num_epoches):
        model.train()
        total_loss = 0.0
        
        # 修复：遍历真实的输入-目标批次对
        for X, Y in zip(input_batches, target_batches):
            # 构建未来掩码
            mask = create_future_mask(seq_len, device)
            
            # 前向传播
            logits = model(X, mask)  # (batch_size, seq_len, vocab_size)
            
            # 计算损失（此时目标Y是输入X错位1位，真正学习“下一个字符”）
            loss = criterion(
                logits.reshape(-1, model.vocab_size),  # (batch_size*seq_len, vocab_size)
                Y.reshape(-1)  # (batch_size*seq_len)
            )
            
            # 反向传播+优化（真正更新参数）
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪
            optimizer.step()
            
            # 累计损失
            total_loss += loss.item()
        
        # 学习率调度
        scheduler.step()
        
        # 计算真实的困惑度
        avg_loss = total_loss / total_batches
        perplexity = math.exp(avg_loss) if avg_loss < 10 else float('inf')  # 避免exp溢出
        perplexity_history.append(perplexity)
        
        # 打印真实训练信息（会看到损失逐渐下降）
        print(f"Epoch [{epoch+1}/{num_epoches}] | 平均损失: {avg_loss:.4f} | 困惑度: {perplexity:.4f}")
        
        # 每10轮生成示例（验证是否真的学到规律）
        if (epoch + 1) % 10 == 0:
            generator = PoemGenerator(model, processor, device)
            test_poem = generator.beam_search_generate("碧玉妆成一树高", beam_width=5)
            print(f"\n生成示例：\n{test_poem}\n" + "-"*50)
    
    return perplexity_history

# ====================== 5. 绘制perplexity曲线（无修改） ======================
def plot_perplexity_curve(perplexity_history: List[float], save_path: str = "perplexity_curve.png"):
    """
    绘制困惑度（perplexity）随训练轮次（epoch）变化的折线图
    :param perplexity_history: 每轮训练的困惑度列表
    :param save_path: 图像保存路径（默认当前目录）
    """
    # 构建轮次列表
    epochs = list(range(1, len(perplexity_history) + 1))
    
    # 创建画布
    plt.figure(figsize=(12, 6))
    
    # 绘制折线图
    plt.plot(epochs, perplexity_history, color="#2E86AB", linewidth=2.5, marker="o", markersize=4, label="困惑度（Perplexity）")
    
    # 设置图像标题和坐标轴标签
    plt.title("Transformer古诗词模型 - 困惑度随训练轮次变化曲线", fontsize=16, pad=20)
    plt.xlabel("训练轮次（Epoch）", fontsize=12)
    plt.ylabel("困惑度（Perplexity）", fontsize=12)
    
    # 设置网格（增强可读性）
    plt.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
    
    # 设置图例
    plt.legend(loc="upper right", fontsize=10)
    
    # 调整坐标轴范围（优化显示效果）
    plt.xlim(0, len(epochs) + 1)
    plt.ylim(0, max(perplexity_history) * 1.1)
    
    # 保存图像（高分辨率）
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"\n困惑度曲线已保存至：{save_path}")
    
    # 显示图像（可选，在有界面环境下生效）
    plt.show()

# ====================== 主程序（无修改，调用优化后的字体配置） ======================
if __name__ == "__main__":
    # 1. 配置参数
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CORPUS_FILE_PATH = "poems_formatted.txt"  # 你的古诗词语料文件路径
    EMBED_DIM = 512
    NUM_HEADS = 8
    NUM_LAYERS = 6
    FF_DIM = 2048
    DROPOUT = 0.1
    BATCH_SIZE = 16
    SEQ_LEN = 28
    NUM_EPOCHES = 100
    MAX_GEN_LEN = 28  # 七言绝句完整长度（4句×7字）
    BEAM_WIDTH = 10

    # 2. 初始化matplotlib中文显示（调用优化后的配置）
    setup_matplotlib_chinese()

    # 3. 初始化语料处理器并加载语料
    processor = PoemCorpusProcessor()
    encoded_corpus = processor.load_and_preprocess_corpus(CORPUS_FILE_PATH)
    print(f"语料加载完成 | 词汇表大小: {processor.vocab_size} | 语料序列长度: {len(encoded_corpus)}")

    # 4. 初始化Transformer模型
    model = PoemTransformer(
        vocab_size=processor.vocab_size,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ff_dim=FF_DIM,
        dropout=DROPOUT
    ).to(DEVICE)
    print(f"Transformer模型初始化完成，设备: {DEVICE}")

    # 5. 训练模型（接收perplexity历史列表）
    perplexity_history = train_poem_transformer(
        model=model,
        processor=processor,
        encoded_corpus=encoded_corpus,
        device=DEVICE,
        batch_size=BATCH_SIZE,
        seq_len=SEQ_LEN,
        num_epoches=NUM_EPOCHES
    )

    # 6. 绘制并保存perplexity曲线
    plot_perplexity_curve(perplexity_history)

    # 7. 初始化生成器并进行古诗词续写
    generator = PoemGenerator(model=model, processor=processor, device=DEVICE)
    prompt = "碧玉"  # 输入提示词
    print(f"\n开始续写古诗词，提示词：{prompt}")
    poem = generator.beam_search_generate(
        prompt=prompt,
        max_gen_len=MAX_GEN_LEN,
        beam_width=BEAM_WIDTH
    )
    print("\n续写完成的七言绝句：")
    print(poem)