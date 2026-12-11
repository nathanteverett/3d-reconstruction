import MarkdownIt from 'markdown-it';

const markdown = new MarkdownIt({ html: false, breaks: true, linkify: true });

// Replies are untrusted. Only web links can open through Tauri's external opener.
markdown.validateLink = (url) => /^https?:\/\//i.test(url);
markdown.renderer.rules.link_open = (tokens, index, options, _env, renderer) => {
  tokens[index].attrSet('target', '_blank');
  tokens[index].attrSet('rel', 'noopener noreferrer');
  return renderer.renderToken(tokens, index, options);
};

// Show the description without fetching images from an agent-supplied address.
markdown.renderer.rules.image = (tokens, index, options, env, renderer) =>
  markdown.utils.escapeHtml(renderer.renderInlineAsText(tokens[index].children ?? [], options, env));

markdown.renderer.rules.table_open = () => '<div class="md-table"><table>\n';
markdown.renderer.rules.table_close = () => '</table></div>\n';

// Older replies sometimes use a literal bullet. Only translate markers in prose;
// fenced and indented code blocks must retain their exact contents.
export function renderMarkdown(text: string): string {
  if (/^[ \t]*•[ \t]/m.test(text)) {
    const lines = text.replace(/\r\n?/g, '\n').split('\n');
    const tokens = markdown.parse(text, {});
    for (const token of tokens) {
      if (token.type !== 'paragraph_open' || !token.map) continue;
      for (let i = token.map[0]; i < token.map[1]; i++) {
        lines[i] = lines[i].replace(/^([ \t]*)•(?=[ \t])/, '$1-');
      }
    }
    text = lines.join('\n');
  }
  return markdown.render(text).trimEnd();
}
