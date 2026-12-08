// Initialize both editorial players and videos added by the trial-detail modal.
(() => {
  const players = new WeakSet();
  function initialize(root) {
    const videos = root.matches?.('video') ? [root] : root.querySelectorAll?.('video') || [];
    for (const video of videos) {
      if (players.has(video)) continue;
      players.add(video);
      const line = document.createElement('label');
      line.className = 'play';
      const choice = document.createElement('select');
      choice.setAttribute('aria-label', 'Playback speed');
      for (const rate of [0.5, 1, 2, 3, 6]) choice.add(new Option(rate + '×', rate));
      choice.value = '1';
      line.append('Playback ', choice);
      video.after(line);
      let chosen = false;
      const setDefault = () => {
        if (!chosen) video.playbackRate = video.duration > 20 ? 6 : 1;
        choice.value = String(video.playbackRate);
      };
      choice.addEventListener('change', () => {
        chosen = true;
        video.playbackRate = Number(choice.value);
      });
      video.addEventListener('loadedmetadata', setDefault);
      video.addEventListener('ratechange', () => { choice.value = String(video.playbackRate); });
      if (video.readyState >= 1) setDefault();
    }
  }
  document.addEventListener('DOMContentLoaded', () => {
    initialize(document);
    new MutationObserver(records => {
      for (const record of records) for (const node of record.addedNodes) {
        if (node.nodeType === Node.ELEMENT_NODE) initialize(node);
      }
    }).observe(document.body, {childList: true, subtree: true});
  });
})();
