'use strict';
{
  const toc = document.querySelector('.toc'),
    links = new Map([...toc.querySelectorAll('a')].map(a => [a.hash.slice(1), a]));
  const eye = new IntersectionObserver(
    list => {
      for (const { target, isIntersecting: on } of list) {
        const a = links.get(target.id);
        a.toggleAttribute('aria-current', false);
        if (!on) continue;
        a.setAttribute('aria-current', 'true');
        if (toc.scrollWidth > toc.clientWidth)
          toc.scrollTo({ left: a.offsetLeft - (toc.clientWidth - a.offsetWidth) / 2 });
      }
    },
    { rootMargin: '-35% 0px -65% 0px' },
  );
  for (const id of links.keys()) eye.observe(document.getElementById(id));
  for (const b of document.querySelectorAll('.copy'))
    b.onclick = async () => {
      const code = b.previousElementSibling;
      try {
        await navigator.clipboard.writeText(code.textContent);
        b.textContent = 'Copied';
      } catch {
        getSelection().selectAllChildren(code);
        b.textContent = 'Selected';
      }
      setTimeout(() => (b.textContent = 'Copy'), 1600);
    };
}
