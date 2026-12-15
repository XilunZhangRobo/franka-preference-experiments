document.addEventListener('DOMContentLoaded', () => {
  for (const player of document.querySelectorAll('video')) {
    const line = document.createElement('label');
    line.className = 'play';
    const choice = document.createElement('select');
    for (const rate of [0.5,1,2,3,6]) choice.add(new Option(rate + '×', rate));
    choice.value = '1';
    line.append('Playback ', choice);
    player.after(line);
    let initialized = false;
    const initialize = () => {
      if (initialized) return;
      initialized = true;
      const rate = player.dataset.review === 'true' ? 1 : (player.duration > 20 ? 6 : 1);
      player.playbackRate = rate;
      choice.value = String(rate);
    };
    choice.addEventListener('change', () => {
      initialized = true;
      player.playbackRate = Number(choice.value);
    });
    player.addEventListener('loadedmetadata', initialize);
    if (player.readyState >= 1) initialize();
  }
});
