// Where the host doesn't send the headers for using several processor cores, a
// service worker adds them (public/isolate.js). It takes effect after one
// reload, done straight away and only if nothing has been opened yet.
export async function isolate(untouched) {
  if (import.meta.env.DEV || crossOriginIsolated || !navigator.serviceWorker) return;
  try {
    await navigator.serviceWorker.register(`${import.meta.env.BASE_URL}isolate.js`);
    await navigator.serviceWorker.ready;
    if (sessionStorage.getItem('isolated') || !untouched()) return; // tried already, or too late
    sessionStorage.setItem('isolated', 'tried');
    location.reload();
  } catch (error) {
    console.warn('Splitting will use one processor core:', error);
  }
}
