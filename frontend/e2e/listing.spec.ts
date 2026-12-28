import { expect, test } from '@playwright/test'
import { fileURLToPath } from 'node:url'

// A catalog chair pasted onto a room photo (evals/ci, ABO CC BY 4.0); (332, 357) is a point on the chair.
const PHOTO = fileURLToPath(new URL('../../evals/ci/photos/A1Fi-U4nSQL.jpg', import.meta.url))
const ON_ITEM = { x: 332, y: 357 }

test('a new seller goes from photo to saved listing', async ({ page }) => {
  await page.goto('/')

  // Sign up with a fresh account every run (your own photo needs an account; the sample doesn't)
  await page.getByRole('button', { name: 'Use your own photo' }).click()
  await page.getByRole('button', { name: 'New here? Create an account' }).click()
  await page.getByLabel('Email').fill(`e2e-${Date.now()}@example.com`)
  await page.getByLabel('Password').fill('e2e-password-1')
  await page.getByRole('button', { name: 'Create account' }).click()

  // Choose the photo, then tap the chair: photo pixels -> where that pixel is on screen
  await page.locator('input[type=file]').first().setInputFiles(PHOTO)
  const target = page.getByRole('button', { name: /Tap the item you are selling/ })
  const img = target.locator('img')
  await expect(img).toHaveJSProperty('complete', true)
  const natural = await img.evaluate((el: HTMLImageElement) => ({ w: el.naturalWidth, h: el.naturalHeight }))
  await img.scrollIntoViewIfNeeded()
  const box = (await img.boundingBox())!
  await page.mouse.click(box.x + (ON_ITEM.x / natural.w) * box.width, box.y + (ON_ITEM.y / natural.h) * box.height)

  // Cut-out, photo check, what ListRight saw and eBay's categories come back from the worker
  await expect(page.getByAltText('The item cut out onto a white background')).toBeVisible()
  await expect(page.getByText(/Background removed/)).toBeVisible()
  await expect(page.getByRole('textbox', { name: 'What is it?' })).not.toHaveValue('')
  await expect(page.getByRole('radio', { checked: true })).toHaveCount(1)

  // eBay's details for that category: answer what it requires, as a seller would
  await expect(page.getByRole('heading', { name: 'Details buyers filter by' })).toBeVisible()
  await expect(page.locator('.rows')).toBeVisible()
  const asking = page.locator('.row.row-ask')
  for (let i = 0; i < 10 && (await asking.count()) > 0; i++) { // an answered row stops asking: always take the first
    const row = asking.first()
    const typed = row.locator('input.text')
    if (await typed.count()) await typed.fill('Unbranded')
    else await row.locator('.ask button.chip').first().click()
  }
  await expect(asking).toHaveCount(0)

  // Write, then save; the saved listing shows up under My listings
  await page.getByRole('button', { name: 'Write title and description' }).click()
  await expect(page.getByRole('button', { name: 'Save listing' })).toBeVisible()
  const title = await page.getByRole('article', { name: 'Your listing' }).locator('.preview-title').textContent()
  await page.getByRole('button', { name: 'Save listing' }).click()
  await expect(page.getByRole('button', { name: 'Saved to My listings' })).toBeDisabled()

  await page.getByRole('navigation', { name: 'Account' }).getByRole('button', { name: 'My listings' }).click()
  await expect(page.locator('ol.saved > li')).toHaveCount(1)
  if (title) await expect(page.locator('ol.saved h3')).toHaveText(title)
})

test('a visitor without an account runs the sample photo', async ({ page }) => {
  await page.goto('/')
  const target = page.getByRole('button', { name: /Tap the item you are selling/ })
  const img = target.locator('img')
  await expect(img).toHaveJSProperty('complete', true)
  await img.scrollIntoViewIfNeeded()
  const box = (await img.boundingBox())!
  await page.mouse.click(box.x + (339 / 768) * box.width, box.y + (274 / 768) * box.height) // on the lamp
  await expect(page.getByRole('radio', { name: /^Lamps Home & Garden/ })).toBeChecked()
  await expect(page.getByRole('heading', { name: 'Details buyers filter by' })).toBeVisible()
  await expect(page.getByRole('button', { name: /Save listing/ })).toHaveCount(0)
})
