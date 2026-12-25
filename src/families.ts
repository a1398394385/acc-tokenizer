/**
 * 模型族映射与 Kimi K3 预分词正则定义。
 */

/** 支持真实词表的模型族标识。 */
export type AccTokenizerFamily =
  | 'deepseek'
  | 'glm'
  | 'kimi'
  | 'qwen'
  | 'minimax'
  | 'grok'
  | 'gemma'
  | 'llama'
  | 'seed'
  | 'step'
  | 'claude'
  | 'gpt-o200k'
  | 'gpt-cl100k'

/** 离线 HF `tokenizer.json.gz` 资产文件名映射。 */
export const HF_TOKENIZER_FILES: Readonly<
  Record<'deepseek' | 'glm' | 'qwen' | 'minimax' | 'grok' | 'gemma' | 'llama' | 'seed' | 'step', string>
> = Object.freeze({
  deepseek: 'deepseek-v4.tokenizer.json.gz',
  glm: 'glm-5.tokenizer.json.gz',
  qwen: 'qwen-3.6.tokenizer.json.gz',
  minimax: 'minimax-m2.tokenizer.json.gz',
  grok: 'grok-2.tokenizer.json.gz',
  gemma: 'gemma-3.tokenizer.json.gz',
  llama: 'llama-3.1.tokenizer.json.gz',
  seed: 'seed-oss.tokenizer.json.gz',
  step: 'step-3.5.tokenizer.json.gz',
})

/**
 * Kimi K3 / K3.1-Pro 预分词正则（来源：moonshotai/Kimi-K3.1-Pro tokenization_kimi.py）。
 * 将 Python `&&[\p{Han}]` 等写法等价转换为 Rust fancy-regex 支持的 Unicode 语法。
 */
export const KIMI_K3_PAT_STR = [
  '[\\p{Script=Han}]+',
  "[^\\r\\n\\p{L}\\p{N}]?(?:(?!\\p{Script=Han})[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}])*(?:(?!\\p{Script=Han})[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}])+(?:'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD]))?",
  "[^\\r\\n\\p{L}\\p{N}]?(?:(?!\\p{Script=Han})[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}])+(?:(?!\\p{Script=Han})[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}])*(?:'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD]))?",
  '\\p{N}{1,3}',
  ' ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*',
  '\\s*[\\r\\n]+',
  '\\s+(?!\\S)',
  '\\s+',
].join('|')

/**
 * 按模型标识解析所属分词器模型族；未覆盖模型或空输入返回 `null`（调用方回退 `chars/4`）。
 * @param modelId - 模型标识（允许携带 `provider/` 前缀）。
 * @returns 匹配的模型族；未匹配时为 `null`。
 */
export function resolveFamily(modelId: string | undefined): AccTokenizerFamily | null {
  if (!modelId) return null
  const normalized = modelId.trim().toLowerCase()
  if (!normalized) return null

  const slashIndex = normalized.lastIndexOf('/')
  const leaf = slashIndex >= 0 ? normalized.slice(slashIndex + 1) : normalized
  if (!leaf) return null

  if (leaf.startsWith('deepseek')) return 'deepseek'
  if (leaf.startsWith('glm') || leaf.startsWith('chatglm')) return 'glm'
  if (leaf.startsWith('kimi') || leaf.startsWith('moonshot')) return 'kimi'
  if (leaf.startsWith('qwen') || leaf.startsWith('qwq')) return 'qwen'
  if (leaf.startsWith('minimax')) return 'minimax'
  if (leaf.startsWith('grok')) return 'grok'
  if (leaf.startsWith('gemma') || leaf.startsWith('gemini')) return 'gemma'
  if (leaf.startsWith('llama')) return 'llama'
  if (leaf.startsWith('seed') || leaf.startsWith('doubao')) return 'seed'
  if (leaf.startsWith('step')) return 'step'
  if (leaf.startsWith('claude')) return 'claude'
  if (leaf.startsWith('gpt-3.5') || /^gpt-4(?:$|-0|-32k|-turbo|-vision)/.test(leaf)) {
    return 'gpt-cl100k'
  }
  if (leaf.startsWith('gpt') || /^o[134](?:[-.]|$)/.test(leaf)) {
    return 'gpt-o200k'
  }
  return null
}
