// Shows the Markdown that the model writes. It makes elements and never HTML text, so a reply cannot put code into
// the page. It does not make links: a wrong or bad address must stay visible.
function inline(parent, text) {
  for (const part of text.split(/(`[^`\n]+`|\*\*[^\n]+?\*\*|(?<![\w*])\*[^\s*][^*\n]*\*(?![\w*]))/)) {
    const size = part.startsWith('**') ? 2 : 1;
    const name = part.length <= 2 * size ? null : part[0] === '`' ? 'code' : part[0] === '*' ? ['em', 'strong'][size - 1] : null;
    if (!name || !part.endsWith(part.slice(0, size))) {
      parent.append(part);
      continue;
    }
    const element = document.createElement(name);
    const content = part.slice(size, -size);
    if (name === 'code') element.textContent = content;
    else inline(element, content);
    parent.append(element);
  }
}

function markdown(text) {
  const out = document.createDocumentFragment();
  const add = (parent, name) => parent.appendChild(document.createElement(name));
  let code = null;
  let list = null;
  let lines = [];
  const endParagraph = () => {
    if (lines.length) inline(add(out, 'p'), lines.join('\n'));
    lines = [];
  };
  for (const line of text.split('\n')) {
    const fence = /^\s*```/.test(line);
    if (code) {
      if (fence) code = null;
      else code.append(`${line}\n`);
      continue;
    }
    const item = line.match(/^(\s*)(?:[-*+]|(\d+)[.)])\s+(.*)/);
    const heading = line.match(/^#{1,6}\s+(.*)/);
    if (!fence && !item && !heading && line.trim()) {
      list = null;
      lines.push(line);
      continue;
    }
    endParagraph();
    if (fence) code = add(add(out, 'pre'), 'code');
    if (fence || heading) list = null;
    if (heading) inline(add(out, 'h2'), heading[1]);
    if (item) {
      const [, indent, number, content] = item;
      const name = number ? 'ol' : 'ul';
      if (list?.localName !== name) list = add(out, name);
      const element = add(list, 'li');
      if (number) element.value = number;
      element.style.marginInlineStart = `${Math.min(indent.length, 12) / 2}em`;
      inline(element, content);
    }
  }
  endParagraph();
  return out;
}
