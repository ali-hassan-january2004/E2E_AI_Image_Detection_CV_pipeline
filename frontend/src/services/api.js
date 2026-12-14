import * as ort from 'onnxruntime-web'

const BASE = import.meta.env.BASE_URL
const MODEL_URL = `${BASE}models/model.onnx`
const CONFIG_URL = `${BASE}models/model_config.json`
let sessionPromise
let configPromise

ort.env.wasm.wasmPaths = new URL(/* @vite-ignore */ '../models/', import.meta.url).href
ort.env.wasm.numThreads = 1

async function loadConfig() {
  if (!configPromise) {
    configPromise = fetch(CONFIG_URL).then(async (response) => {
      if (!response.ok) throw new Error('Could not load the model configuration.')
      return response.json()
    })
  }
  return configPromise
}

async function loadSession() {
  if (!sessionPromise) {
    sessionPromise = ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    })
  }
  return sessionPromise
}

async function imageTensor(file, size) {
  const bitmap = await createImageBitmap(file)
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('This browser cannot process images.')

  const side = Math.min(bitmap.width, bitmap.height)
  const sx = (bitmap.width - side) / 2
  const sy = (bitmap.height - side) / 2
  context.drawImage(bitmap, sx, sy, side, side, 0, 0, size, size)
  bitmap.close()

  const pixels = context.getImageData(0, 0, size, size).data
  const tensor = new Float32Array(3 * size * size)
  const plane = size * size
  const mean = [0.485, 0.456, 0.406]
  const std = [0.229, 0.224, 0.225]

  for (let index = 0; index < plane; index += 1) {
    const source = index * 4
    for (let channel = 0; channel < 3; channel += 1) {
      const value = pixels[source + channel] / 255
      tensor[channel * plane + index] = (value - mean[channel]) / std[channel]
    }
  }

  return new ort.Tensor('float32', tensor, [1, 3, size, size])
}

export async function predictImage(file) {
  const [config, session] = await Promise.all([loadConfig(), loadSession()])
  const image = await imageTensor(file, config.size)
  const output = await session.run({ image })
  const logits = output.logits.data
  if (!logits || logits.length < 2) throw new Error('The model returned an invalid result.')

  const maximum = Math.max(logits[0], logits[1])
  const real = Math.exp(logits[0] - maximum)
  const fake = Math.exp(logits[1] - maximum)
  const fakeProbability = fake / (real + fake)

  return {
    fake: fakeProbability,
    model: config.model || 'resnet18',
    gradcam: null,
  }
}
