/** Wait for the private Server transaction before refreshing the selected model. */
export async function waitForMotionOperation(api, result, onProgress = () => {},
 delay = () => new Promise(resolve => setTimeout(resolve, 900))) {
 if (!result.operation_id) return;
 const url = result.status_url || `/api/animation-operations/${result.operation_id}`;
 while (true) {
  const status = await api(url, {cache: 'no-store'});
  if (status.operation_error || ['error', 'cancelled'].includes(status.state)) {
   throw Error(status.operation_error || status.error || status.stage || 'Animation edit did not complete.');
  }
  if (status.state === 'done') return;
  onProgress(status.stage || 'Saving animation edit…');
  await delay();
 }
}
