/**
 * 原生绑定不可用或模型未知时的 `chars/4` 估算回退。
 */

/**
 * 按 `Math.ceil(text.length / 4)` 估算纯文本 token 数。
 * @param text - 待估算文本。
 * @returns 估算 token 数；空串返回 `0`。
 */
export function fallbackEstimateTokens(text: string): number {
  if (!text) return 0
  return Math.ceil(text.length / 4)
}
