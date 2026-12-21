# acc-tokenizer

供 ACC 上下文压缩插件复用的多模型 Rust N-API 分词器包。内置离线 gzip 词表与 `chars/4` 安全回退，不耦合宿主消息类型。

## 支持的模型族

| 模型族 (`AccTokenizerFamily`) | 词表 / 编码 | 说明 |
| --- | --- | --- |
| `deepseek` | `deepseek-v4.tokenizer.json.gz` | 精确 |
| `glm` | `glm-5.tokenizer.json.gz` | 精确 |
| `kimi` | `kimi-k3.tiktoken.model.gz` + `KIMI_K3_PAT_STR` | 精确 |
| `qwen` | `qwen-3.6.tokenizer.json.gz` | 精确 |
| `minimax` | `minimax-m2.tokenizer.json.gz` | 精确（共享 `200064` 词表） |
| `grok` | `grok-2.tokenizer.json.gz` | 近似（Grok-2 社区词表） |
| `claude` | `tiktoken-rs::cl100k_base()` | 近似（依赖宿主 `usage` 锚点校准） |
| `gpt-o200k` | `tiktoken-rs::o200k_base()` | 精确 |
| `gpt-cl100k` | `tiktoken-rs::cl100k_base()` | 精确 |

未匹配模型或当前平台缺少 `native/prebuilt/native-tokenizer.<platform>-<arch>.node` 时，回退 `Math.ceil(text.length / 4)`。

## 命令

```sh
pnpm run build        # 编译 dist/
pnpm run typecheck    # 类型检查
pnpm run test         # 单 worker 运行 vitest
pnpm run build:native # 重编当前平台 Rust N-API 绑定
```
