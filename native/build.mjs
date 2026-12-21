import { execFileSync } from 'node:child_process'
import { copyFileSync, existsSync, mkdirSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = dirname(fileURLToPath(import.meta.url))
execFileSync('cargo', ['build', '--release'], { cwd: root, stdio: 'inherit' })

const ext =
  process.platform === 'darwin'
    ? 'dylib'
    : process.platform === 'win32'
      ? 'dll'
      : 'so'
const prefix = process.platform === 'win32' ? '' : 'lib'
const built = resolve(root, 'target', 'release', `${prefix}acc_native_tokenizer.${ext}`)
if (!existsSync(built)) {
  throw new Error(`Rust native tokenizer artifact not found: ${built}`)
}

const prebuiltDir = resolve(root, 'prebuilt')
mkdirSync(prebuiltDir, { recursive: true })
const target = resolve(prebuiltDir, `native-tokenizer.${process.platform}-${process.arch}.node`)
copyFileSync(built, target)
console.log(`Built native tokenizer: ${target}`)
