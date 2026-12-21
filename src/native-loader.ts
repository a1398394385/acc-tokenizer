/**
 * 按当前 `platform-arch` 懒加载预编译 Rust N-API 分词器绑定。
 */

import { existsSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

/** 原生分词器实例接口。 */
export interface NativeTokenizerInstance {
  countTokens(text: string): number
  countTokensBatchAsync(texts: string[]): Promise<number[]>
}

/** 原生 `.node` 导出接口。 */
export interface NativeTokenizerBinding {
  NativeTokenizer: {
    fromHfGzip(path: string): NativeTokenizerInstance
    fromKimiGzip(path: string, patStr: string): NativeTokenizerInstance
    fromOpenai(encoding: string): NativeTokenizerInstance
  }
}

const require = createRequire(import.meta.url)
const moduleDir = dirname(fileURLToPath(import.meta.url))
const prebuiltPath = resolve(
  moduleDir,
  '..',
  'native',
  'prebuilt',
  `native-tokenizer.${process.platform}-${process.arch}.node`,
)

let cachedBinding: NativeTokenizerBinding | null | undefined
let warnedUnavailable = false

function warnOnce(message: string): void {
  if (warnedUnavailable) return
  warnedUnavailable = true
  console.warn(`[acc-tokenizer] ${message}`)
}

/**
 * 加载当前平台的预编译 `.node` 绑定；缺失或加载失败时仅告警一次并返回 `null`。
 * @returns 原生绑定对象；不可用时为 `null`。
 */
export function loadNativeTokenizerBinding(): NativeTokenizerBinding | null {
  if (cachedBinding !== undefined) return cachedBinding
  if (!existsSync(prebuiltPath)) {
    warnOnce(`未找到原生绑定 ${prebuiltPath}，回退 chars/4 估算`)
    cachedBinding = null
    return null
  }
  try {
    cachedBinding = require(prebuiltPath) as NativeTokenizerBinding
  } catch (err) {
    const reason = err instanceof Error ? err.message : String(err)
    warnOnce(`加载原生绑定 ${prebuiltPath} 失败（${reason}），回退 chars/4 估算`)
    cachedBinding = null
  }
  return cachedBinding
}
