/**
 * 多模型真实分词器对外入口：Rust N-API 懒加载 + 进程级单例缓存 + `chars/4` 安全回退。
 */

import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { fallbackEstimateTokens } from './fallback.ts'
import {
  HF_TOKENIZER_FILES,
  KIMI_K3_PAT_STR,
  resolveFamily,
  type AccTokenizerFamily,
} from './families.ts'
import { loadNativeTokenizerBinding } from './native-loader.ts'

export { fallbackEstimateTokens } from './fallback.ts'
export { resolveFamily, type AccTokenizerFamily } from './families.ts'

/** 纯文本 token 计数器接口。 */
export interface AccTokenCounter {
  /** 当前计数器的模型族；回退 `chars/4` 时为 `null`。 */
  readonly family: AccTokenizerFamily | null
  /** 是否使用原生 Rust 词表（`false` 表示回退 `chars/4`）。 */
  readonly exact: boolean
  /** 同步计数单个文本。 */
  (text: string): number
  /** 多核异步批量计数（无原生绑定时分片让出事件循环回退 `chars/4`）。 */
  countBatchAsync(texts: readonly string[]): Promise<number[]>
}

const TOKENIZER_ASSETS_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..', 'assets', 'tokenizers')
const familyCounterCache = new Map<AccTokenizerFamily, AccTokenCounter>()
const warnedFamilies = new Set<AccTokenizerFamily>()

function createFallbackCounter(): AccTokenCounter {
  const counter = ((text: string): number => fallbackEstimateTokens(text)) as AccTokenCounter
  Object.defineProperty(counter, 'family', { value: null, enumerable: true })
  Object.defineProperty(counter, 'exact', { value: false, enumerable: true })
  counter.countBatchAsync = async (texts: readonly string[]): Promise<number[]> => {
    if (texts.length === 0) return []
    const results = new Array<number>(texts.length)
    for (let index = 0; index < texts.length; index += 1) {
      results[index] = fallbackEstimateTokens(texts[index] ?? '')
      if (index > 0 && (index & 31) === 0) {
        await new Promise<void>((resolveTick) => setImmediate(resolveTick))
      }
    }
    return results
  }
  return counter
}

const fallbackCounter = createFallbackCounter()

function warnFamilyOnce(family: AccTokenizerFamily, reason: string): void {
  if (warnedFamilies.has(family)) return
  warnedFamilies.add(family)
  console.warn(`[acc-tokenizer] ${family} 原生分词器初始化失败（${reason}），回退 chars/4 估算`)
}

function tryBuildNativeCounter(family: AccTokenizerFamily): AccTokenCounter | null {
  const binding = loadNativeTokenizerBinding()
  if (!binding) return null
  try {
    const nativeTok = (() => {
      switch (family) {
        case 'deepseek':
        case 'glm':
        case 'qwen':
        case 'minimax':
        case 'grok':
        case 'gemma':
        case 'llama':
        case 'seed':
        case 'step': {
          const assetPath = resolve(TOKENIZER_ASSETS_DIR, HF_TOKENIZER_FILES[family])
          return binding.NativeTokenizer.fromHfGzip(assetPath)
        }
        case 'kimi': {
          const assetPath = resolve(TOKENIZER_ASSETS_DIR, 'kimi-k3.tiktoken.model.gz')
          return binding.NativeTokenizer.fromKimiGzip(assetPath, KIMI_K3_PAT_STR)
        }
        case 'gpt-o200k':
          return binding.NativeTokenizer.fromOpenai('o200k_base')
        case 'gpt-cl100k':
        case 'claude':
          return binding.NativeTokenizer.fromOpenai('cl100k_base')
      }
    })()

    const counter = ((text: string): number => {
      if (!text) return 0
      return nativeTok.countTokens(text)
    }) as AccTokenCounter
    Object.defineProperty(counter, 'family', { value: family, enumerable: true })
    Object.defineProperty(counter, 'exact', { value: true, enumerable: true })
    counter.countBatchAsync = (texts: readonly string[]): Promise<number[]> => {
      if (texts.length === 0) return Promise.resolve([])
      return nativeTok.countTokensBatchAsync([...texts])
    }
    return counter
  } catch (err) {
    warnFamilyOnce(family, err instanceof Error ? err.message : String(err))
    return null
  }
}

/**
 * 获取指定模型族的进程级单例计数器；缺失原生绑定或词表加载失败时回退 `chars/4`。
 * @param family - 目标模型族。
 * @returns 对应的 token 计数器（同一模型族复用同一个实例）。
 */
export function getTokenCounterForFamily(family: AccTokenizerFamily): AccTokenCounter {
  const cached = familyCounterCache.get(family)
  if (cached) return cached

  const counter = tryBuildNativeCounter(family) ?? fallbackCounter
  familyCounterCache.set(family, counter)
  return counter
}

/**
 * 按模型标识获取对应的 token 计数器；未知模型或空值直接返回 `chars/4` 回退计数器。
 * @param modelId - 模型标识（允许携带 `provider/` 前缀）。
 * @returns 对应的 token 计数器。
 */
export function getTokenCounter(modelId: string | undefined): AccTokenCounter {
  const family = resolveFamily(modelId)
  if (!family) return fallbackCounter
  return getTokenCounterForFamily(family)
}

/**
 * 同步计数单个文本。
 * @param modelId - 模型标识；未知时回退 `chars/4`。
 * @param text - 待计数文本。
 * @returns token 数。
 */
export function countTokens(modelId: string | undefined, text: string): number {
  return getTokenCounter(modelId)(text)
}

/**
 * 异步批量计数多个文本。
 * @param modelId - 模型标识；未知时回退 `chars/4`。
 * @param texts - 待计数文本列表。
 * @returns 与输入等长的 token 数数组。
 */
export function countTokensBatchAsync(
  modelId: string | undefined,
  texts: readonly string[],
): Promise<number[]> {
  return getTokenCounter(modelId).countBatchAsync(texts)
}
