'use strict';
{
  const $ = id => document.getElementById(id),
    num = v => v.toLocaleString('en'),
    picture = (k, end = '') => `data/maps/${k}${end}.webp`;
  const ABOUT = {
    herd: 'Six mammoths in three dimensions, fitted as one table',
    rolls: 'Swiss rolls in three dimensions, fitted as one table',
    zoo: 'Five shapes in three dimensions, fitted as one table',
  };
  const start = all => {
    const kinds = ['All', ...new Set(all.map(e => e.kind))],
      rest = all.filter(e => !e.data);
    let shown = rest,
      at = 0;
    $('pairs').innerHTML = all
      .filter(e => e.data)
      .map(
        e =>
          `<figure><div class="two"><div><p class="lab"><b>a</b>Data</p><div class="plot"><img src="${picture(e.key, '_data')}" loading="lazy" width="720" height="720" alt="The data in three dimensions" style="width:100%;height:100%;object-fit:contain"></div></div><div><p class="lab"><b>b</b>Map</p><div class="plot"><img src="${picture(e.key)}" loading="lazy" width="720" height="720" alt="The map" style="width:100%;height:100%;object-fit:contain"></div></div></div><figcaption><b>${e.title}.</b> ${ABOUT[e.key]} of ${num(e.n)} rows.</figcaption></figure>`,
      )
      .join('');
    const wall = () => {
      $('wall').innerHTML = shown
        .map(
          (e, i) =>
            `<button type="button" data-i="${i}"><img loading="lazy" width="720" height="720" src="${picture(e.key)}" alt="">${e.title}</button>`,
        )
        .join('');
    };
    $('kinds').innerHTML = kinds
      .map(
        k =>
          `<button type="button" aria-pressed="${k === 'All'}" data-k="${k}">${k} <small>${k === 'All' ? all.length : all.filter(e => e.kind === k).length}</small></button>`,
      )
      .join('');
    $('kinds').onclick = ev => {
      const b = ev.target.closest('button');
      if (!b) return;
      for (const c of $('kinds').children) c.setAttribute('aria-pressed', c === b);
      const k = b.dataset.k;
      shown = k === 'All' ? rest : rest.filter(e => e.kind === k);
      $('pairs').hidden = k !== 'All' && k !== all.find(e => e.data).kind;
      wall();
      scrollTo({ top: 0 });
    };
    const open = i => {
      at = (i + shown.length) % shown.length;
      const e = shown[at];
      $('onePicture').src = picture(e.key);
      $('onePicture').alt = `Map: ${e.title}`;
      $('oneTitle').textContent = e.title;
      $('oneList').innerHTML = [
        ['Rows', num(e.n)],
        ['Columns', num(e.d)],
        e.groups && ['Groups', num(e.groups)],
        e.kept && ['Ten nearest kept', e.kept.toFixed(2)],
        e.order && ['Order of distances, ρ', e.order.toFixed(2)],
        e.s && ['Time to fit', `${Math.round(e.s)} s`],
      ]
        .filter(Boolean)
        .map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`)
        .join('');
      if (!$('one').open) $('one').showModal();
    };
    $('wall').onclick = ev => {
      const b = ev.target.closest('button');
      if (b) open(+b.dataset.i);
    };
    $('prev').onclick = () => open(at - 1);
    $('next').onclick = () => open(at + 1);
    $('shut').onclick = () => $('one').close();
    $('one').onclick = ev => {
      if (ev.target === $('one')) $('one').close();
    };
    $('one').onkeydown = ev => {
      if (ev.key === 'ArrowLeft') open(at - 1);
      if (ev.key === 'ArrowRight') open(at + 1);
    };
    wall();
  };
  fetch('data/gallery.json')
    .then(r => r.json())
    .then(start);
}
