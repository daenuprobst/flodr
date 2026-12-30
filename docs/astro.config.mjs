import starlight from '@astrojs/starlight';
import { execFileSync } from 'node:child_process';
import { readdirSync, readFileSync } from 'node:fs';
import { defineConfig } from 'astro/config';
import remarkFlodr from './remark.mjs';

// the website is in public/, the docs lie under it
const base = '/flodr';
const docs = `${base}/docs`;
// signatures from src/flodr and the example scripts; part of the config, so a change in
// them re-renders the pages
const sigs = JSON.parse(execFileSync('python3', ['signatures.py']));
for (const f of readdirSync('../examples').filter((f) => f.endsWith('.py'))) {
	sigs[`examples/${f}`] = readFileSync(`../examples/${f}`, 'utf8').trimEnd();
}

// where the pages were before there was a website
const redirects = {};
for (const f of readdirSync('docs', { recursive: true }).filter((f) => f.endsWith('.md') && f !== 'index.md')) {
	const page = f.replace(/\.md$/, '');
	redirects[`/${page}`] = `${docs}/${page}/`;
}

export default defineConfig({
	site: 'https://daenuprobst.github.io',
	base,
	redirects,
	markdown: { remarkPlugins: [[remarkFlodr, { base: docs, sigs }]] },
	integrations: [
		starlight({
			title: 'FloDR',
			description: 'Invertible dimensionality reduction with one network',
			favicon: '/logo.svg',
			// dark like the website, unless the reader has chosen
			head: [{ tag: 'script', content: "localStorage['starlight-theme'] ??= 'dark'" }],
			components: { SocialIcons: './src/Menu.astro' },
			editLink: { baseUrl: 'https://github.com/daenuprobst/flodr/edit/main/docs/' },
			customCss: ['./src/styles/custom.css'],
			sidebar: [
				{ label: 'Introduction', slug: 'docs' },
				'docs/installation',
				'docs/quickstart',
				{
					label: 'User guide',
					items: [
						'docs/guide/fitting',
						'docs/guide/new-points',
						'docs/guide/inverse',
						'docs/guide/density',
						'docs/guide/audit',
						'docs/guide/visualisation',
						'docs/guide/scikit-learn',
					],
				},
				{
					label: 'Examples',
					items: ['docs/examples/fashion-mnist', 'docs/examples/paul15', 'docs/examples/benchmark'],
				},
				{ label: 'API', items: ['docs/api/flodr', 'docs/api/viz', 'docs/api/training'] },
			],
		}),
	],
});
