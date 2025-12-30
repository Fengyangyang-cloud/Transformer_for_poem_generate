import math
from d2l import torch as d2l
import torch
from torch import nn
from torch.nn import functional as F
import time
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
import re

def load_dataset(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    poem_chars = []
    pattern = re.compile(r'[^\u4e00-\u9fa5]')
    for line in lines:
        line = line.strip()
        if '|' in line:
            content = line.split('|')[1].strip()
            pure_chars = pattern.sub('', content)
            if len(pure_chars) > 0:
                poem_chars.extend(list(pure_chars))
    
    char_set = sorted(list(set(poem_chars)))
    char_to_idx = {char: idx for idx, char in enumerate(char_set)}
    idx_to_char = {idx: char for idx, char in enumerate(char_set)}
    vocab_size = len(char_set)
    
    indices = [char_to_idx[char] for char in poem_chars]
    
    return indices, char_to_idx, idx_to_char, vocab_size

def train_iter_random(indices, batch_size, time_steps, device):
    indices = torch.tensor(indices, dtype=torch.long, device=device)
    max_valid_length = len(indices) - 1
    num_examples = max_valid_length // time_steps
    if num_examples == 0:
        raise ValueError("数据长度不足，请减小batch_size或time_steps")
    num_batches = num_examples // batch_size
    
    rand_indices = torch.randperm(num_examples, device=device)
    
    for i in range(num_batches):
        batch_start = i * batch_size
        batch_end = (i + 1) * batch_size
        batch_indices = rand_indices[batch_start:batch_end]
        
        X = torch.zeros((batch_size, time_steps), dtype=torch.long, device=device)
        Y = torch.zeros((batch_size, time_steps), dtype=torch.long, device=device)
        
        for j, idx in enumerate(batch_indices):
            start = idx * time_steps
            end = start + time_steps
            if end + 1 > max_valid_length:
                continue
            X[j, :] = indices[start:end]
            Y[j, :] = indices[start+1:end+1]
        
        if torch.any(X) and torch.any(Y):
            yield X, Y

def train_iter_consecutive(indices, batch_size, time_steps, device):
    indices = torch.tensor(indices, dtype=torch.long, device=device)
    max_valid_length = len(indices) - 1
    
    single_batch_total_length = batch_size * time_steps
    if single_batch_total_length == 0:
        raise ValueError("batch_size和time_steps不能为0")
    
    max_effective_total_length = (max_valid_length // single_batch_total_length) * single_batch_total_length
    if max_effective_total_length == 0:
        raise ValueError("数据长度不足")
    
    valid_indices = indices[:max_effective_total_length + 1]
    
    valid_total_length = valid_indices.shape[0]
    divisible_length = (valid_total_length // batch_size) * batch_size
    valid_indices = valid_indices[:divisible_length]
    
    try:
        valid_indices = valid_indices.reshape((batch_size, -1))
    except RuntimeError as e:
        raise RuntimeError(f"重塑失败，建议减小batch_size，错误信息：{e}")
    
    num_batches = max_effective_total_length // single_batch_total_length
    for i in range(num_batches):
        start = i * time_steps
        end = start + time_steps
        X = valid_indices[:, start:end]
        Y = valid_indices[:, start+1:end+1]
        
        if X.shape == Y.shape and X.numel() > 0:
            yield X, Y

class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, dropout=0.1, max_len=1000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :].to(x.device)
        return self.dropout(x)

def create_look_ahead_mask(size, device):
    mask = torch.triu(torch.ones((size, size), device=device), diagonal=1)
    mask = mask.bool()
    return mask

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim 必须能被 num_heads 整除"
        
        self.w_q = nn.Linear(embed_dim, embed_dim)
        self.w_k = nn.Linear(embed_dim, embed_dim)
        self.w_v = nn.Linear(embed_dim, embed_dim)
        self.w_o = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
    
    def scaled_dot_product_attention(self, q, k, v, mask=None):
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask, -1e9)
        
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        output = torch.matmul(attn_weights, v)
        return output, attn_weights
    
    def split_heads(self, x):
        batch_size, time_steps, embed_dim = x.shape
        x = x.reshape(batch_size, time_steps, self.num_heads, self.head_dim)
        return x.transpose(1, 2)
    
    def combine_heads(self, x):
        batch_size, num_heads, time_steps, head_dim = x.shape
        x = x.transpose(1, 2).reshape(batch_size, time_steps, self.embed_dim)
        return x
    
    def forward(self, q, k, v, mask=None):
        q = self.w_q(q)
        k = self.w_k(k)
        v = self.w_v(v)
        
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)
        
        attn_output, _ = self.scaled_dot_product_attention(q, k, v, mask)
        
        attn_output = self.combine_heads(attn_output)
        
        output = self.w_o(attn_output)
        return output

class FeedForwardNetwork(nn.Module):
    def __init__(self, embed_dim, ff_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class TransformerDecoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.ffn = FeedForwardNetwork(embed_dim, ff_dim, dropout)
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x, look_ahead_mask):
        attn_output = self.self_attn(x, x, x, look_ahead_mask)
        attn_output = self.dropout1(attn_output)
        x = self.norm1(x + attn_output)
        
        ffn_output = self.ffn(x)
        ffn_output = self.dropout2(ffn_output)
        x = self.norm2(x + ffn_output)
        
        return x

class TransformerPoemModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, ff_dim, 
                 device, dropout=0.2, max_len=1000):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.device = device
        self.dropout = dropout
        
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        self.pos_encoding = PositionalEncoding(embed_dim, dropout, max_len)
        
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        
        self.fc_out = nn.Linear(embed_dim, vocab_size)
        
        self.best_state_dict = None
        self.to(device)
    
    def forward(self, X, mask=None):
        batch_size, time_steps = X.shape
        
        x = self.embedding(X)
        x = self.pos_encoding(x)
        
        if mask is None:
            look_ahead_mask = create_look_ahead_mask(time_steps, self.device)
            look_ahead_mask = look_ahead_mask.unsqueeze(0).unsqueeze(0)
        else:
            look_ahead_mask = mask
        
        for decoder_layer in self.decoder_layers:
            x = decoder_layer(x, look_ahead_mask)
        
        output = self.fc_out(x)
        output = output.reshape(-1, self.vocab_size)
        
        return output, ()
    
    def __call__(self, X, state=()):
        return self.forward(X)
    
    def initial_state(self, batch_size, device):
        return ()
    
    def save_best_params(self):
        self.best_state_dict = self.state_dict().copy()
    
    def load_best_params(self):
        if self.best_state_dict is not None:
            self.load_state_dict(self.best_state_dict)
    
    def generate(self, X):
        self.eval()
        with torch.no_grad():
            output, _ = self.forward(X)
        return output,()

def RNN_predict(prefix_word, num_predict_words, transformer_net, char_to_idx, 
                idx_to_char, device, poem_type="seven", beam_width=10):
    for char in prefix_word:
        if char not in char_to_idx:
            raise ValueError(f"提示词中包含未学习的字符：{char}")
    
    transformer_net.eval()
    outputs = [char_to_idx[char] for char in prefix_word]
    beams = [(outputs.copy(), 0.0)]
    
    if len(outputs) > 1:
        for i in range(1, len(outputs)):
            new_beams = []
            for (seq, prob) in beams:
                X = torch.tensor([seq], device=device).long()
                y, _ = transformer_net.generate(X)
                log_probs = F.log_softmax(y[-1:], dim=1)
                topk_probs, topk_indices = torch.topk(log_probs, beam_width, dim=1)
                
                for j in range(beam_width):
                    new_seq = seq.copy()
                    new_char_idx = topk_indices[0][j].item()
                    new_seq.append(new_char_idx)
                    new_prob = prob + topk_probs[0][j].item()
                    new_beams.append((new_seq, new_prob))
            
            new_beams.sort(key=lambda x: x[2] if len(x)==3 else x[1], reverse=True)
            beams = new_beams[:beam_width]
            outputs = beams[0][0]
    
    line_length = 7 if poem_type == "seven" else 5
    generated_chars_count = len(outputs)
    rhyme_candidates = ["山", "天", "烟", "川", "边", "年", "田", "泉", "闲", "寒", "帆", "残", "欢", "安", "关"]
    rhyme_char = None
    
    if generated_chars_count >= line_length * 2:
        rhyme_idx = line_length * 2 - 1
        rhyme_char = idx_to_char[outputs[rhyme_idx]] if outputs[rhyme_idx] in idx_to_char else rhyme_candidates[0]
    
    for j in range(num_predict_words):
        new_beams = []
        for (seq, prob) in beams:
            X = torch.tensor([seq], device=device).long()
            y, _ = transformer_net.generate(X)
            log_probs = F.log_softmax(y[-1:], dim=1)
            
            if len(seq) > 0:
                last_char_idx = seq[-1]
                log_probs[0][last_char_idx] -= 5000.0
            
            current_line_pos = (generated_chars_count + j) % line_length
            if current_line_pos > 0:
                line_start_idx = len(seq) - current_line_pos
                line_chars_idx = seq[line_start_idx:]
                for char_idx in line_chars_idx:
                    log_probs[0][char_idx] -= 2000.0
            
            if current_line_pos == line_length - 1:
                line_num = (generated_chars_count + j + 1) // line_length
                if line_num in [2, 4]:
                    if rhyme_char and rhyme_char in char_to_idx:
                        rhyme_idx = char_to_idx[rhyme_char]
                        log_probs[0][rhyme_idx] += 1000.0
                    else:
                        for rhyme_candidate in rhyme_candidates:
                            if rhyme_candidate in char_to_idx:
                                rc_idx = char_to_idx[rhyme_candidate]
                                log_probs[0][rc_idx] += 500.0
            
            topk_probs, topk_indices = torch.topk(log_probs, beam_width, dim=1)
            for k in range(beam_width):
                new_seq = seq.copy()
                new_char_idx = topk_indices[0][k].item()
                new_seq.append(new_char_idx)
                new_prob = prob + topk_probs[0][k].item()
                new_beams.append((new_seq, new_prob))
        
        new_beams.sort(key=lambda x: x[1], reverse=True)
        beams = new_beams[:beam_width]
        outputs = beams[0][0]
    
    predict_chars = [idx_to_char[i] for i in outputs]
    poem_lines = []
    
    for i in range(0, len(predict_chars), line_length):
        line_chars = predict_chars[i:i+line_length]
        if len(line_chars) == line_length:
            poem_lines.append(''.join(line_chars))
    
    max_lines = 4
    poem_lines = poem_lines[:max_lines]
    final_poem = ""
    for idx, line in enumerate(poem_lines):
        if idx == 0 or idx == 2:
            final_poem += line + "，\n"
        else:
            final_poem += line + "。\n"
    
    return final_poem.strip()

def grad_clipping(transformer_net, theta):
    parameters = [p for p in transformer_net.parameters() if p.requires_grad]
    gradient_sqrt_sum = 0.0
    for param in parameters:
        if param.grad is not None:
            gradient_sqrt_sum += torch.sum(param.grad ** 2) + 1e-8
    norm = torch.sqrt(gradient_sqrt_sum)
    
    if norm > theta:
        for param in parameters:
            if param.grad is not None:
                param.grad[:] *= theta / norm

def RNN_train(prefix_word, num_predict_words, transformer_net, lr,
              vocab_size, indices, is_random_iter, num_epoches, time_steps,
              grad_clipping_theta, batch_size, pred_period, idx_to_char,
              char_to_idx, device):
    data_sample_iter_function = train_iter_random if is_random_iter else train_iter_consecutive
    loss = nn.CrossEntropyLoss()
    optimizer = Adam(transformer_net.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-6)
    scheduler = StepLR(optimizer, step_size=30, gamma=0.85)
    
    best_perplexity = float('inf')
    patience = 15
    patience_counter = 0
    print("开始训练 Transformer 唐诗生成模型...")

    transformer_net.train()

    for epoch in range(num_epoches):
        loss_sum, num_sample, start = 0.0, 0, time.time()
        data_iter = data_sample_iter_function(indices, batch_size, time_steps, device)

        for X, Y in data_iter:
            batch_size_current, time_steps_current = X.shape
            y = Y.T.reshape(-1)
            X, y = X.to(device).long(), y.to(device).long()
            
            y_hat, _ = transformer_net(X)
            
            y = y[:y_hat.shape[0]]
            
            if y_hat.shape[0] > 0 and y.shape[0] > 0 and y_hat.shape[0] == y.shape[0]:
                l = loss(y_hat, y).mean()
            else:
                continue

            optimizer.zero_grad()
            l.backward()
            grad_clipping(transformer_net, grad_clipping_theta)
            optimizer.step()

            loss_sum += l.item() * y.shape[0]
            num_sample += y.shape[0]

        scheduler.step()

        current_perplexity = math.exp(loss_sum / (num_sample + 1e-8)) if num_sample > 0 else float('inf')

        if current_perplexity < best_perplexity - 1e-3:
            best_perplexity = current_perplexity
            patience_counter = 0
            transformer_net.save_best_params()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n早停触发，停止于epoch {epoch+1}，最佳perplexity：{best_perplexity:.4f}")
                break

        if (epoch + 1) % pred_period == 0:
            print('-' * 50)
            print(f'epoch {epoch+1}, perplexity {current_perplexity:.4f}, lr {scheduler.get_last_lr()[0]:.6f}, time {time.time()-start:.2f} sec')
            generated_poem = RNN_predict(prefix_word, num_predict_words, transformer_net, 
                                         char_to_idx, idx_to_char, device, poem_type="seven")
            print(f"\n生成七言诗示例：\n{generated_poem}")
            print('-' * 50)

    transformer_net.load_best_params()

if __name__ == "__main__":
    device = d2l.try_gpu()
    print(f"使用设备：{device}")

    try:
        indices, char_to_idx, idx_to_char, vocab_size = load_dataset("poem_seven.txt")
        print(f"语料加载成功！词汇表大小：{vocab_size}，语料序列长度：{len(indices)}")
    except FileNotFoundError:
        raise FileNotFoundError("未找到poem文件")

    batch_size = 16
    time_steps = 32
    embed_dim = 128
    num_heads = 4
    num_layers = 2
    ff_dim = 256
    num_epoches = 300
    lr = 0.0015
    grad_clipping_theta = 1.0
    predict_period = 10
    num_predict_words = 28

    transformer_net = TransformerPoemModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        ff_dim=ff_dim,
        device=device,
        dropout=0.2
    )

    RNN_train(
        prefix_word='月',
        num_predict_words=num_predict_words,
        transformer_net=transformer_net,
        lr=lr,
        vocab_size=vocab_size,
        indices=indices,
        is_random_iter=False,
        num_epoches=num_epoches,
        time_steps=time_steps,
        grad_clipping_theta=grad_clipping_theta,
        batch_size=batch_size,
        pred_period=predict_period,
        idx_to_char=idx_to_char,
        char_to_idx=char_to_idx,
        device=device
    )

    print("\n" + "=" * 60)
    print("训练完成，开始生成自定义七言诗：")
    custom_prefix = "月"
    custom_poem = RNN_predict(
        custom_prefix, num_predict_words, transformer_net,
        char_to_idx, idx_to_char, device, poem_type="seven"
    )
    print(f"\n提示词：{custom_prefix}")
    print(f"\n生成七言诗：\n{custom_poem}")