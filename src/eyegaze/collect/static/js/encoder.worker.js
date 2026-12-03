// Encodes camera frames to JPEG off the main thread, so stimulus drawing stays smooth.
let canvas = null;
let ctx = null;

self.onmessage = async (e) => {
  const { header, bmp, quality } = e.data;
  try {
    if (!canvas || canvas.width !== bmp.width || canvas.height !== bmp.height) {
      canvas = new OffscreenCanvas(bmp.width, bmp.height);
      ctx = canvas.getContext('2d', { alpha: false });
    }
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
    const blob = await canvas.convertToBlob({ type: 'image/jpeg', quality });
    const buf = await blob.arrayBuffer();
    header.w = canvas.width;
    header.h = canvas.height;
    self.postMessage({ header, buf }, [buf]);
  } catch (err) {
    try { bmp.close(); } catch { /* already closed */ }
    self.postMessage({ header, error: String(err) });
  }
};
