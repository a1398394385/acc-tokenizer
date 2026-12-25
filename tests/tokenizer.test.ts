import { describe, expect, it, vi } from 'vitest'
import {
  countTokens,
  countTokensBatchAsync,
  fallbackEstimateTokens,
  getTokenCounter,
  getTokenCounterForFamily,
  resolveFamily,
  type AccTokenizerFamily,
} from '../src/index.ts'

const ALL_FAMILIES: readonly AccTokenizerFamily[] = [
  'deepseek',
  'glm',
  'kimi',
  'qwen',
  'minimax',
  'grok',
  'gemma',
  'llama',
  'seed',
  'step',
  'claude',
  'gpt-o200k',
  'gpt-cl100k',
]

describe('resolveFamily', () => {
  it('maps all 8 vendor families with and without provider prefixes', () => {
    expect(resolveFamily('deepseek-v3')).toBe('deepseek')
    expect(resolveFamily('openrouter/deepseek/deepseek-r1')).toBe('deepseek')
    expect(resolveFamily('glm-5')).toBe('glm')
    expect(resolveFamily('chatglm-4')).toBe('glm')
    expect(resolveFamily('kimi-k2')).toBe('kimi')
    expect(resolveFamily('moonshotai/Kimi-K3.1-Pro')).toBe('kimi')
    expect(resolveFamily('qwen-3.6-plus')).toBe('qwen')
    expect(resolveFamily('qwq-32b')).toBe('qwen')
    expect(resolveFamily('MiniMax-M2.5')).toBe('minimax')
    expect(resolveFamily('minimax/MiniMax-M4')).toBe('minimax')
    expect(resolveFamily('grok-4')).toBe('grok')
    expect(resolveFamily('x-ai/grok-2-1212')).toBe('grok')
    expect(resolveFamily('google/gemini-2.5-pro')).toBe('gemma')
    expect(resolveFamily('gemma-3-27b-it')).toBe('gemma')
    expect(resolveFamily('meta-llama/Llama-3.3-70B-Instruct')).toBe('llama')
    expect(resolveFamily('llama-4-scout')).toBe('llama')
    expect(resolveFamily('ByteDance-Seed/Seed-OSS-36B-Instruct')).toBe('seed')
    expect(resolveFamily('doubao-1.5-pro')).toBe('seed')
    expect(resolveFamily('stepfun-ai/Step-3.5-Flash')).toBe('step')
    expect(resolveFamily('anthropic/claude-sonnet-4')).toBe('claude')
    expect(resolveFamily('gpt-3.5-turbo')).toBe('gpt-cl100k')
    expect(resolveFamily('gpt-4')).toBe('gpt-cl100k')
    expect(resolveFamily('gpt-4-turbo')).toBe('gpt-cl100k')
    expect(resolveFamily('gpt-4-vision-preview')).toBe('gpt-cl100k')
    expect(resolveFamily('gpt-4-32k')).toBe('gpt-cl100k')
    expect(resolveFamily('gpt-4-0125-preview')).toBe('gpt-cl100k')
    expect(resolveFamily('gpt-4o')).toBe('gpt-o200k')
    expect(resolveFamily('openai/gpt-5')).toBe('gpt-o200k')
    expect(resolveFamily('o1-mini')).toBe('gpt-o200k')
    expect(resolveFamily('o3')).toBe('gpt-o200k')
    expect(resolveFamily('o4-mini')).toBe('gpt-o200k')
  })

  it('returns null for unknown or blank model ids', () => {
    expect(resolveFamily(undefined)).toBeNull()
    expect(resolveFamily('')).toBeNull()
    expect(resolveFamily('   ')).toBeNull()
    expect(resolveFamily('custom/local-foo')).toBeNull()
    expect(resolveFamily('mistral-large')).toBeNull()
  })
})

describe('native tokenizers', () => {
  const sample = '主动上下文压缩（ACC）在长对话场景中保留前缀稳定性。{"tool":"read_file","path":"src/index.ts"}'

  it('loads native Rust backend for every family and caches instances', () => {
    for (const family of ALL_FAMILIES) {
      const counter = getTokenCounterForFamily(family)
      expect(counter.family, `family ${family}`).toBe(family)
      expect(counter.exact, `exact ${family}`).toBe(true)
      expect(getTokenCounterForFamily(family)).toBe(counter)
      expect(counter('')).toBe(0)
      expect(counter(sample)).toBeGreaterThan(10)
    }
  }, 30_000)

  it('distinguishes real vocabulary counts from chars/4 fallback on Chinese text', () => {
    const chinese = '这是一段用于校验真实分词器与四字符估算差异的中文技术文本。'
    const fallback = fallbackEstimateTokens(chinese)
    expect(countTokens('gpt-4o', chinese)).not.toBe(fallback)
    expect(countTokens('deepseek-v4', chinese)).not.toBe(fallback)
    expect(countTokens('minimax-m2', chinese)).toBeGreaterThan(5)
    expect(countTokens('grok-2', chinese)).toBeGreaterThan(5)
    expect(countTokens('kimi-k3', chinese)).toBeGreaterThan(5)
  })

  it('handles Kimi Han pre-tokenization consistently', () => {
    const kimi = getTokenCounter('kimi-k3')
    expect(kimi.exact).toBe(true)
    const count = kimi('你好world12345！\n测试\t文本')
    expect(count).toBeGreaterThan(5)
    expect(kimi('你好') + kimi('world')).toBeGreaterThan(0)
  })

  it('uses cl100k_base for both claude and gpt-cl100k', () => {
    expect(countTokens('claude-sonnet-4', sample)).toBe(countTokens('gpt-4', sample))
  })

  it('matches sync counts with async batch counts (including >=16 rayon path)', async () => {
    const batch = Array.from({ length: 20 }, (_, i) => (i % 5 === 0 ? '' : `${sample} #${i}`))
    for (const model of ['deepseek-v4', 'kimi-k3', 'minimax-m2', 'grok-2', 'gpt-4o']) {
      const sync = batch.map((item) => countTokens(model, item))
      const asyncCounts = await countTokensBatchAsync(model, batch)
      expect(asyncCounts, `batch parity for ${model}`).toEqual(sync)
    }
  })

  it('falls back to chars/4 for unknown models', async () => {
    const counter = getTokenCounter('unknown-model-xyz')
    expect(counter.family).toBeNull()
    expect(counter.exact).toBe(false)
    expect(counter('abcdefgh')).toBe(2)
    expect(counter('abcdefghi')).toBe(3)
    expect(await counter.countBatchAsync(['', 'abcd', 'abcde'])).toEqual([0, 1, 2])
  })
})

describe('missing native binding fallback', () => {
  it('falls back cleanly to chars/4 when loader returns null', async () => {
    vi.resetModules()
    vi.doMock('../src/native-loader.ts', () => ({
      loadNativeTokenizerBinding: () => null,
    }))
    try {
      const mod = await import('../src/index.ts')
      const counter = mod.getTokenCounter('gpt-4o')
      expect(counter.family).toBeNull()
      expect(counter.exact).toBe(false)
      expect(counter('123456789')).toBe(3)
      expect(await mod.countTokensBatchAsync('deepseek-v4', ['', '1234', '12345'])).toEqual([0, 1, 2])
    } finally {
      vi.doUnmock('../src/native-loader.ts')
      vi.resetModules()
    }
  })
})
