# My Answers to the Problems in This Assignment

## 2.1 Understanding Unicode

### (a)

`chr(0)` returns the Unicode null character.

### (b)

Calling its `__repr__()` gets the return `'\x00'`, while printing it directly displays no visible character. 

### (c)

This character will display as `'\x00'` in the text's string representation, but won't display any visible character when printed. 

## 2.2 Unicode Encodings

### (a)

UTF-8 is generally more space-efficient for text containing many ASCII characters, as it uses only one byte per ASCII character, whereas UTF-16 and UTF-32 use at least two and four bytes, respectively.

### (b)

The input byte string b'\xe6\x88\x91\xe6\x98\xaf\xe4\xba\xba', which represents "我是人", raises a UnicodeDecodeError. 

```python
Traceback (most recent call last):
  File "<python-input-1>", line 1, in <module>
    decode_utf8_bytes_to_str_wrong("我是人".encode("utf-8"))
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<python-input-0>", line 2, in decode_utf8_bytes_to_str_wrong
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
                    ~~~~~~~~~~~~~~~~~^^^^^^^^^
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe6 in position 0: unexpected end of data
```

This is because the function attempts to decode each byte separately, whereas non-ASCII characters may require multiple bytes that must be decoded together.

### (c)

The byte sequence b'\xe6\x88' is invalid UTF-8 because 0xe6 indicates the start of a three-byte sequence, but only one continuation byte (0x88) is provided.

## 3.5 Transformer Accounting

### (a) Number of trainable parameters and memory requirements

The total number of trainable parameters is

$$
\begin{aligned}
N &= 2Vd+L(4d^2+3dd_{\mathrm{ff}}+2d)+d\\
&=1,640,452,800.
\end{aligned}
$$

Using single-precision floating-point representation (FP32), loading the model parameters requires $4N=6,561,811,200$ bytes, or approximately **6.56 GB (6.11 GiB)**.

### (b) Matrix multiplications and total FLOPs

Let $T=1024$, $d=1600$, $d_{\mathrm{ff}}=4288$, $H=25$, $d_h=64$, $L=48$, and $V=50257$. Each matrix multiplication of shape $(m,n)\times(n,p)$ requires $2mnp$ FLOPs.

| Matrix multiplication | FLOPs per block | FLOPs across all layers |
|---|---:|---:|
| Query projection | $2Td^2$ | 251,658,240,000 |
| Key projection | $2Td^2$ | 251,658,240,000 |
| Value projection | $2Td^2$ | 251,658,240,000 |
| Attention scores $QK^\top$ | $2T^2d$ | 161,061,273,600 |
| Attention-weighted values $AV$ | $2T^2d$ | 161,061,273,600 |
| Attention output projection | $2Td^2$ | 251,658,240,000 |
| FFN input projection $W_1$ | $2Tdd_{\mathrm{ff}}$ | 674,444,083,200 |
| FFN gate projection $W_3$ | $2Tdd_{\mathrm{ff}}$ | 674,444,083,200 |
| FFN output projection $W_2$ | $2Tdd_{\mathrm{ff}}$ | 674,444,083,200 |
| LM head | — | 164,682,137,600 |

Therefore, the total number of FLOPs required for one forward pass is

$$
\begin{aligned}
C_{\mathrm{forward}}
&=L(8Td^2+4T^2d+6Tdd_{\mathrm{ff}})
+2TdV\\
&=\boxed{3,516,769,894,400}.
\end{aligned}
$$

This corresponds to approximately **3.517 TFLOPs per forward pass**.

### (c) Components requiring the most FLOPs

The SwiGLU feed-forward networks consume the largest proportion of the total FLOPs (57.53%), followed by the attention projection layers (28.62%). The attention score and weighted-value computations account for 9.16%, while the LM head accounts for the remaining 4.68%.

### (d) FLOPs breakdown for different model sizes

The vocabulary size and context length remain unchanged, and $d_{\mathrm{ff}}$ is chosen as the nearest multiple of 64 to $8d/3$.

| Model | Layers | $d$ | Heads | $d_{\mathrm{ff}}$ |
|---|---:|---:|---:|---:|
| GPT-2 Small | 12 | 768 | 12 | 2048 |
| GPT-2 Medium | 24 | 1024 | 16 | 2752 |
| GPT-2 Large | 36 | 1280 | 20 | 3392 |
| GPT-2 XL | 48 | 1600 | 25 | 4288 |

| Component | Small | Medium | Large | XL |
|---|---:|---:|---:|---:|
| QKV projections | 14.91% | 18.62% | 20.49% | 21.47% |
| Attention output projection | 4.97% | 6.21% | 6.83% | 7.16% |
| Attention scores | 6.63% | 6.21% | 5.46% | 4.58% |
| Attention-weighted values | 6.63% | 6.21% | 5.46% | 4.58% |
| SwiGLU FFN | 39.76% | 50.05% | 54.30% | 57.53% |
| LM head | 27.10% | 12.70% | 7.45% | 4.68% |
| **Total FLOPs** | **0.292 T** | **0.830 T** | **1.769 T** | **3.517 T** |

As the model size increases, the attention projections and feed-forward networks account for a larger proportion of the total FLOPs because their computational costs scale quadratically with the model dimension. In contrast, the relative contributions of the attention score computation, attention-weighted values, and LM head decrease.

### (e) Increasing the context length to 16,384

Increasing the context length from 1,024 to 16,384 increases the total forward-pass FLOPs from $3.517\times10^{12}$ to $1.336\times10^{14}$, corresponding to approximately **37.98 times** the original computational cost.

The combined contribution of attention score and weighted-value computations increases from 9.16% to 61.73% because these operations scale quadratically with the sequence length, whereas attention projections, feed-forward networks, and the LM head scale linearly.

