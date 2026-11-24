// Writes SCRIPT.md (the speaker script) from notes.js. Usage: node make_script.js
const fs = require('fs');
global.window = {};
eval(fs.readFileSync(__dirname + '/notes.js', 'utf8'));
const N = window.NOTES;
let md = '# Bean Talk check-in: speaker script\n\nAbout 35 seconds per slide, under 10 minutes in total. Press **N** in the deck to open the presenter view with these notes, a timer and the next slide.\n\n';
const bySpeaker = {};
N.forEach((n, i) => { (bySpeaker[n.speaker] = bySpeaker[n.speaker] || []).push(i + 1); });
md += '| Speaker | Slides |\n|---|---|\n' + Object.entries(bySpeaker).map(([s, v]) => `| ${s} | ${v.join(', ')} |`).join('\n') + '\n\n';
N.forEach((n, i) => { const words = n.text.split(/\s+/).length; md += `## ${i + 1}. ${n.title}\n\n**${n.speaker}** · ~${Math.round(words / 2.5)} s\n\n${n.text}\n\n`; });
fs.writeFileSync(__dirname + '/SCRIPT.md', md);
console.log('SCRIPT.md', N.length, 'slides,', Math.round(N.reduce((a, n) => a + n.text.split(/\s+/).length, 0) / 2.5 / 60 * 10) / 10, 'min at 150 wpm');
