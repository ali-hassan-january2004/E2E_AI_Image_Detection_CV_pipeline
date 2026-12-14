export function validateImage(file) {
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) return 'Choose a JPG, PNG or WEBP image.'
  if (file.size > 5 * 1024 * 1024) return 'This image is over 5 MB. Choose a smaller one.'
  return ''
}
