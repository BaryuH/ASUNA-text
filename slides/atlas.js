/* Atlas: fixed 16:9 stage; independent, local-file-safe decks. */
(() => {
  const stage = document.querySelector('.deck-stage');
  const pages = [...stage.querySelectorAll('.slide')];
  const { series, volume } = document.body.dataset;
  const course = document.querySelector('.cover .course').textContent;
  const number = n => String(n).padStart(2, '0');
  const mark = '<svg class="atlas-mark" viewBox="0 0 32 34" fill="none" aria-hidden="true"><path d="M3 29L16 4l13 25H3Zm7-7 6-10 6 10H10Z" stroke="currentColor" stroke-width="2"/></svg>';
  pages.forEach((page, i) => {
    const header = document.createElement('header'); header.className = 'mast';
    header.innerHTML = mark + '<b></b><span> / ' + volume + '</span><span class="name"></span>';
    header.querySelector('b').textContent = document.title;
    header.lastElementChild.textContent = series;
    page.prepend(header);
    const footer = document.createElement('footer'); footer.className = 'folio';
    footer.innerHTML = '<span class="track" aria-hidden="true">' + pages.map((_, j) => '<i class="' + (i === j ? 'on' : '') + '"></i>').join('') + '</span><span>' + number(i+1) + ' / ' + number(pages.length) + '</span>';
    const credit = document.createElement('span'); credit.className = 'folio-course';
    credit.textContent = course;
    footer.prepend(credit);
    page.append(footer);
  });
  const pad = document.createElement('nav'); pad.className = 'pad'; pad.setAttribute('aria-label','Điều khiển trình chiếu');
  pad.innerHTML = '<button type="button" aria-label="Trang trước" title="Trang trước (←)">←</button><button type="button" aria-label="Ghi chú và nguồn" title="Ghi chú và nguồn (N)">i</button><button type="button" aria-label="Toàn màn hình" title="Toàn màn hình (F)">⛶</button><button type="button" aria-label="Trang sau" title="Trang sau (→)">→</button>';
  // The controls are part of the stage, but not a print slide; keep pages consecutive for pagination.
  stage.prepend(pad);
  const [prev, notes, full, next] = pad.querySelectorAll('button');
  const dialog = document.createElement('dialog'); dialog.className = 'note-dialog'; dialog.setAttribute('aria-labelledby','note-title');
  dialog.innerHTML = '<h2 id="note-title">Ghi chú và nguồn</h2><div class="note-body"></div><form method="dialog"><button>Đóng</button></form>';
  document.body.append(dialog);
  const live = document.createElement('span'); live.className='sr-only'; live.setAttribute('aria-live','polite'); document.body.append(live);
  let current = 0;
  function show(index) {
    current = Math.min(pages.length-1, Math.max(0,index));
    pages.forEach((page,i) => {page.classList.toggle('active',i===current);page.inert=i!==current;page.setAttribute('aria-hidden',String(i!==current));});
    prev.disabled=current===0; next.disabled=current===pages.length-1;
    live.textContent='Trang '+(current+1)+': '+(pages[current].dataset.label || pages[current].querySelector('h1,h2').textContent);
  }
  function go(i) {if(i>=0 && i<pages.length && i!==current) location.hash=String(i+1);}
  function fromHash(){const n=Number(location.hash.slice(1));show(Number.isInteger(n)&&n>0?n-1:0);}
  function resize(){const s=Math.min(innerWidth/1920,innerHeight/1080);stage.style.transform=`translate(${(innerWidth-1920*s)/2}px,${(innerHeight-1080*s)/2}px) scale(${s})`;}
  function showNotes(){const content=dialog.querySelector('.note-body');content.replaceChildren();const note=pages[current].querySelector('.notes');if(note)content.append(...[...note.childNodes].map(n=>n.cloneNode(true)));dialog.showModal();}
  async function fullscreen(){try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}catch{ /* Browser or embed may disallow fullscreen. */ }}
  prev.onclick=()=>go(current-1);next.onclick=()=>go(current+1);notes.onclick=showNotes;full.onclick=fullscreen;
  window.addEventListener('keydown', e=>{if(dialog.open||e.ctrlKey||e.metaKey||e.altKey)return;
    switch(e.key){case 'ArrowRight':case 'PageDown':go(current+1);break;case ' ':if(e.target.closest('button,a'))return;go(current+1);break;case 'ArrowLeft':case 'PageUp':go(current-1);break;case 'Home':go(0);break;case 'End':go(pages.length-1);break;case 'n':case 'N':showNotes();break;case 'f':case 'F':fullscreen();break;default:return;}e.preventDefault();});
  let start;
  stage.addEventListener('touchstart',e=>{start=e.touches.length===1?[e.touches[0].clientX,e.touches[0].clientY]:null;},{passive:true});
  stage.addEventListener('touchend',e=>{if(!start)return;const dx=e.changedTouches[0].clientX-start[0],dy=e.changedTouches[0].clientY-start[1];if(Math.abs(dx)>45&&Math.abs(dx)>1.6*Math.abs(dy))go(current+(dx<0?1:-1));start=null;},{passive:true});
  window.addEventListener('resize',resize);window.addEventListener('hashchange',fromHash);resize();fromHash();
})();
