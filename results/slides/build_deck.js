// Builds results/slides/ask_for_help.pptx from results/slides/figures (made by make_charts.py).
// Run from the repo root:  NODE_PATH=<folder with pptxgenjs> node results/slides/build_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const FIG = path.join(__dirname, "figures");
const OUT = path.join(__dirname, "ask_for_help.pptx");
const INK = "111111", MUTED = "555555", ASK = "1F6FEB", TINT = "F3F5F8";
const FONT = "Arial";
const W = 13.333, MARGIN = 0.6;

// Pixel size of a PNG (IHDR) or GIF (logical screen) so pictures keep their shape.
function pixelSize(file) {
  const b = fs.readFileSync(file);
  if (b.toString("ascii", 0, 3) === "GIF") return [b.readUInt16LE(6), b.readUInt16LE(8)];
  return [b.readUInt32BE(16), b.readUInt32BE(20)];
}

// Place a figure as large as fits in the box, centred horizontally and top-aligned.
function figure(slide, name, x, y, maxW, maxH, alt) {
  const file = path.join(FIG, name);
  const [pw, ph] = pixelSize(file);
  const scale = Math.min(maxW / pw, maxH / ph);
  const w = pw * scale, h = ph * scale;
  slide.addImage({ path: file, x: x + (maxW - w) / 2, y, w, h, altText: alt });
  return { x: x + (maxW - w) / 2, y, w, h };
}

function bullets(slide, items, x, y, w, h, fontSize = 18) {
  slide.addText(
    items.map((text, i) => ({ text, options: { bullet: { indent: 18 }, breakLine: i < items.length - 1 } })),
    { x, y, w, h, fontFace: FONT, fontSize, color: INK, paraSpaceAfter: 10, valign: "top", margin: 0, isTextBox: true },
  );
}

function footnote(slide, text) {
  slide.addText(text, { x: MARGIN, y: 6.95, w: W - 2 * MARGIN, h: 0.35, fontFace: FONT, fontSize: 12, color: MUTED, margin: 0, isTextBox: true });
}

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Ask for help when stuck";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
pres.defineSlideMaster({
  title: "TITLE_ONLY",
  background: { color: "FFFFFF" },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: MARGIN, y: 0.35, w: W - 2 * MARGIN, h: 0.85, fontFace: FONT, fontSize: 34, bold: true, color: INK, valign: "top", margin: 0 }, text: "" } }],
});
pres.defineSlideMaster({ title: "BLANK", background: { color: "FFFFFF" } });

function content(title) {
  const slide = pres.addSlide({ masterName: "TITLE_ONLY" });
  slide.addText(title, { placeholder: "title" });
  return slide;
}

// 1. Cover
{
  const s = pres.addSlide({ masterName: "BLANK" });
  s.addText("Ask for help when stuck", { x: MARGIN, y: 2.3, w: 12, h: 1.1, fontFace: FONT, fontSize: 54, bold: true, color: INK, margin: 0, isTextBox: true });
  s.addText("The robot’s own Q-value decides when a human steps in", { x: MARGIN, y: 3.5, w: 12, h: 0.6, fontFace: FONT, fontSize: 26, color: MUTED, margin: 0, isTextBox: true });
  s.addText("[Team names]  ·  599J  ·  December 2026", { x: MARGIN, y: 6.4, w: 12, h: 0.4, fontFace: FONT, fontSize: 16, color: MUTED, margin: 0, isTextBox: true });
  s.addNotes("Interactive imitation usually treats the person as someone who intervenes whenever they like, and then asks how best to learn from that data. We flip it: the robot asks for help, using only its own Q-function, and the person helps when asked.");
}

// 2. Motivation
{
  const s = content("Who decides when a human steps in?");
  const colW = 5.75, gap = 0.6, y = 1.55;
  s.addShape(pres.shapes.RECTANGLE, { x: MARGIN, y, w: colW, h: 3.6, fill: { color: TINT }, line: { color: TINT } });
  s.addShape(pres.shapes.RECTANGLE, { x: MARGIN + colW + gap, y, w: colW, h: 3.6, fill: { color: TINT }, line: { color: TINT } });
  s.addText("Existing methods", { x: MARGIN + 0.35, y: y + 0.3, w: colW - 0.7, h: 0.5, fontFace: FONT, fontSize: 22, bold: true, color: MUTED, margin: 0, isTextBox: true });
  bullets(s, ["The person intervenes whenever they like.",
    "Extra models or loss terms decide when to ask or what to learn (Reward-DAgger: a trained progress model; RLIF: each intervention becomes a penalty)."],
    MARGIN + 0.35, y + 1.0, colW - 0.7, 2.4);
  s.addText("Our approach", { x: MARGIN + colW + gap + 0.35, y: y + 0.3, w: colW - 0.7, h: 0.5, fontFace: FONT, fontSize: 22, bold: true, color: ASK, margin: 0, isTextBox: true });
  bullets(s, ["Human actions are suboptimal, but people are good at rescuing bad or unfamiliar states.",
    "So the robot asks only when its own Q-value says it is stuck, and simply clones what the person shows."],
    MARGIN + colW + gap + 0.35, y + 1.0, colW - 0.7, 2.4);
  s.addText("Query the human, don’t just record them.", { x: MARGIN, y: 5.6, w: 12, h: 0.7, fontFace: FONT, fontSize: 30, bold: true, color: INK, margin: 0, isTextBox: true });
  s.addNotes("Other methods treat the intervener as fixed: they step in when they like, and the method adds a new model or loss to decide how to use that data. Reward-DAgger trains a progress model to decide when to ask; RLIF turns interventions into a reward for RL. Our bet: human actions are suboptimal, and cloning them where the robot was already fine can hurt. But people generalize well and rescue bad or unfamiliar states easily. So let the robot ask, only when its own Q-function says it is stuck, and simply clone what the person shows. No new model, no new loss.");
}

// 3. Method
{
  const s = content("Ask when stuck");
  s.addShape(pres.shapes.RECTANGLE, { x: MARGIN, y: 1.55, w: 5.6, h: 1.55, fill: { color: TINT }, line: { color: TINT } });
  s.addText([
    { text: "Ask when the robot’s own Q-value stops improving", options: { bold: true, fontSize: 20, breakLine: true } },
    { text: "no new best for 30 steps, or 0.5 below its best", options: { fontSize: 16, color: MUTED } },
  ], { x: MARGIN + 0.3, y: 1.7, w: 5.0, h: 1.3, fontFace: FONT, color: INK, valign: "middle", margin: 0, isTextBox: true });
  bullets(s, ["A “Help me” sign appears; the person takes over, or ignores it.",
    "Every human step is cloned (plain behaviour cloning), on top of RL (RLPD).",
    "No extra model. No extra loss."], MARGIN, 3.45, 5.6, 2.6);
  const g = figure(s, "gif_request_answered.gif", 6.75, 1.55, 6.0, 4.6, "Replay of a Can episode from the person's view: the robot's path, the request, the person's brief takeover, then the robot finishes");
  s.addText("Grey: robot  ·  teal: request showing  ·  blue: person  (William, Can)", { x: g.x, y: g.y + g.h + 0.1, w: g.w, h: 0.35, fontFace: FONT, fontSize: 13, color: MUTED, margin: 0, isTextBox: true });
  s.addNotes("The rule uses only the critic the robot already has: Q of its own mean action. If that value sets no new best for 30 steps, or sits 0.5 below its best for 3 steps, a 'Help me' sign appears for at least one second. The person can take over or ignore it, and can still step in on their own. Everything the person does is cloned with plain behaviour cloning on top of RLPD. The clip is a real request from William's Can session: the request appears, he takes over briefly, hands back, and the robot finishes.");
}

// 4. Headline
{
  const s = content("More successes per human step");
  s.addText("1.7×", { x: MARGIN, y: 1.6, w: 3.6, h: 1.35, fontFace: FONT, fontSize: 72, bold: true, color: ASK, margin: 0, isTextBox: true });
  s.addText("successes per 1k human steps, asking vs. no asking (geometric mean)", { x: MARGIN, y: 3.0, w: 3.6, h: 1.0, fontFace: FONT, fontSize: 16, color: MUTED, margin: 0, isTextBox: true });
  s.addText("6 / 6", { x: MARGIN, y: 4.15, w: 3.6, h: 1.35, fontFace: FONT, fontSize: 72, bold: true, color: ASK, margin: 0, isTextBox: true });
  s.addText("person × task pairs improved", { x: MARGIN, y: 5.55, w: 3.6, h: 0.5, fontFace: FONT, fontSize: 16, color: MUTED, margin: 0, isTextBox: true });
  figure(s, "1_efficiency.png", 4.6, 1.5, 8.1, 5.2, "Bar chart, successes per 1,000 human steps, no asking vs asking: William Can 22 to 54, David Can 9 to 15, Ben Can 6 to 7, William Lift 123 to 129, David Lift 32 to 78, Ben Lift 25 to 50");
  footnote(s, "3 people  ·  Can 30k steps, Lift 10k steps  ·  one session per person and method; session order not balanced");
  s.addNotes("Headline: asking gave more successes per thousand human steps in all six person-and-task pairs, 1.7 times on average (geometric mean of the ratios). The gain differs a lot by person: William Can 2.5 times, David Lift 2.5 times, Ben Lift 2 times, David Can 1.6 times, Ben Can 1.2 times, and William Lift about equal because his robot was already at 100 percent. Caveats: one session per person per method, and the session order was not balanced across people.");
}

// 5. Against other methods
{
  const s = content("Against other methods");
  figure(s, "2_lift_methods.png", MARGIN, 1.4, 7.6, 4.2, "Grouped bars, human steps per success on Lift for each person: William no asking 8, asking 8, RLIF 58, Reward-DAgger-style 33; David 32, 13, 58, 26; Ben 41, 20, 51, 43");
  figure(s, "3_timing.png", 8.7, 1.4, 4.0, 4.2, "Bars for Ben on Lift, human steps per success: no asking 40.7, random asking 30.5, asking when stuck 19.9");
  bullets(s, ["Asking needed the fewest human steps per success for all three people.",
    "Right: Ben got the same requests replayed at fixed times, not when the robot was stuck; that cost 30.5 steps per success vs. 19.9. Timing matters."],
    MARGIN, 5.75, W - 2 * MARGIN, 1.15, 17);
  footnote(s, "Lift, 10k steps  ·  *RLIF: the settings all methods share (−1 penalty)  ·  *Reward-DAgger-style: our demo-trained progress model");
  s.addNotes("On Lift, all three people ran all four methods; each person's bars are shown, so Ben's bars here match the chart on the right. Asking was cheapest per success for everyone (8, 13 and 20 human steps). Two honest caveats. RLIF ran with the settings every method shared, and its -1 signal is small next to our success reward of 10; a version with a larger penalty is being checked. Reward-DAgger needs an image-and-language progress model we can't run, so we trained a small one on the demos; on Can it collapsed (6% success). The right chart is the key control: Ben got the same number of requests at the same times as in his asking session, but not tied to the robot being stuck. That cost 30.5 human steps per success against 19.9, even though it was his fifth Lift session, so when the robot asks matters, not just that it asks.");
}

// 6. How takeovers changed
{
  const s = content("How takeovers changed (Can)");
  figure(s, "8_takeover_paths.png", MARGIN, 1.35, 7.7, 4.25, "Six panels, side view of every takeover's hand path from the can toward the bin, for William, David and Ben, no asking above and asking below; median takeover length 52 to 36, 40 to 30 and 65 to 37 steps, share reaching the bin 38 to 16, 22 to 20 and 34 to 24 percent");
  figure(s, "4_value_phases.png", 8.5, 1.35, 4.2, 4.25, "Lines of the robot's value percentile before, during and after takeovers on Can: no asking 32, 42, 57; asking 31, 35, 45");
  bullets(s, ["With asking, takeovers were shorter for all three people (52→36, 40→30, 65→37 steps) and less often went all the way to the bin.",
    "People step in when the robot’s value is low; with asking, they hand back sooner, at a lower value."],
    MARGIN, 5.75, W - 2 * MARGIN, 1.15, 17);
  footnote(s, "Left: one line per takeover, seen from the side  ·  Right: median over the 6 sessions; value as a percentile of the robot’s recent values");
  s.addNotes("Left: every takeover in the six Can sessions, drawn from the side, with the can on the left and the bin on the right. With asking, the takeovers are shorter for all three people and less often carry the can all the way to the bin: people help with the hard part and hand back. Right: takeovers start when the robot's own value is low, around the 31st percentile, in both modes. With asking, people hand back at a lower value (45th percentile against 57th), so their help is shorter and leaves more of the task to the robot.");
}

// 7. Where help goes
{
  const s = content("Where help goes (Can)");
  const a = figure(s, "5_help_when_fine.png", MARGIN, 1.35, 5.8, 4.1, "Bars, share of takeovers that started while the robot's value was in the top half of its recent values: William 38 to 33 percent, David 49 to 33, Ben 38 to 31");
  const b = figure(s, "6_unfamiliar.png", 6.93, 1.35, 5.8, 4.1, "Bars, distance to the robot's own recent states: no asking, robot's own steps 3.1 cm and where help started 4.0 cm; asking 2.4 and 3.6 cm");
  bullets(s, ["By design, asking moves help to moments when the robot’s own value is low: takeovers at high-value moments fell for all three people (41% → 32% overall)."],
    MARGIN, 5.6, 5.8, 1.3, 17);
  bullets(s, ["A check that doesn’t use the robot’s value: help starts in states farther from anything the robot did itself recently than its own steps are."],
    6.93, 5.6, 5.8, 1.3, 17);
  footnote(s, "High-value: top half of the robot’s values in the same 2k steps  ·  Distance: to the nearest state the robot drove itself in the past 2k steps");
  s.addNotes("Left: the share of takeovers that began while the robot's own value was in the top half, that is, while it was doing fine by its own estimate. It fell for all three people, 41 to 32 percent pooled. Be upfront: the asking rule uses this same value, so part of this drop is the rule doing what it is designed to do; it shows that asking pulls help toward low-value moments, not independent proof that the robot was in trouble. Right is the check that does not use the robot's value: for each takeover start, the distance to the nearest state the robot itself drove in the previous 2,000 steps. Help starts farther out than the robot's own steps, in both modes, and the gap is larger with asking (pooled; 2 of 3 people). These are the unfamiliar states people are good at rescuing, and cloning there adds what the robot lacks. The random-asking control on the previous slide is the other Q-free evidence.");
}

// 8. Lift + takeaway
{
  const s = content("Lift: less help, robot as good");
  figure(s, "7_lift_less_help.png", MARGIN, 1.35, 7.4, 3.6, "Left bars, takeovers per episode on Lift: William 0.25 to 0.26, David 1.02 to 0.39, Ben 1.11 to 0.75; right bars, robot alone success at 10k steps: William 100 to 100, David 93 to 100, Ben 83 to 97 percent");
  bullets(s, ["Lift is simple, so good and bad states look alike to the robot’s value: where people helped barely changed (56% → 53% at high-value moments).",
    "Instead, people helped less often, and the robot alone was as good or better."],
    8.35, 1.6, 4.4, 3.4, 17);
  s.addShape(pres.shapes.RECTANGLE, { x: MARGIN, y: 5.3, w: W - 2 * MARGIN, h: 1.45, fill: { color: TINT }, line: { color: TINT } });
  s.addText([
    { text: "Ask only when stuck, then simply clone.", options: { bold: true, fontSize: 28, breakLine: true } },
    { text: "Next: learn when and how to ask each person.", options: { fontSize: 18, color: MUTED } },
  ], { x: MARGIN + 0.35, y: 5.4, w: W - 2 * MARGIN - 0.7, h: 1.25, fontFace: FONT, color: INK, valign: "middle", margin: 0, isTextBox: true });
  s.addNotes("On Lift the task is simple enough that the robot's value separates good and bad states poorly, so the share of takeovers at high-value moments barely moved (56 to 53 percent). There the gain came from people helping less often: David from 1.02 to 0.39 takeovers per episode, Ben from 1.11 to 0.75; William was already low. And the robot alone, 30 episodes at 10k steps, was as good or better: 93 to 100 percent for David, 83 to 97 for Ben, 100 for William either way. Takeaway: treat the person as someone to ask, not a fixed source of data. A very simple rule on the robot's own Q-function already focuses their help where it counts. The open question is how to decide when and how to ask each person.");
}

// 9. Backup: heatmaps
{
  const s = content("Backup: heatmaps (Can)");
  figure(s, "9_help_heatmap.png", MARGIN, 1.5, W - 2 * MARGIN, 4.0, "Three heatmaps, side view from the can to the bin: where the robot asked, and where people's hands were while in control without and with asking; all concentrate at the can");
  bullets(s, ["The robot’s requests and people’s help both concentrate at the can: picking it up is the hard part."], MARGIN, 5.6, W - 2 * MARGIN, 0.8, 17);
  footnote(s, "All three people pooled  ·  shade: share of steps (or requests) in each cell");
  s.addNotes("Backup if asked where the robot asks. Requests and help both sit at the can, the grasp, which is where the robot is weakest.");
}

// Rewrite the zip without folder entries: Google Drive and other cloud services fail to open files that have them.
pres.write({ outputType: "nodebuffer" }).then(async (buf) => {
  const JSZip = require("jszip");
  const src = await JSZip.loadAsync(buf), dst = new JSZip();
  for (const [name, entry] of Object.entries(src.files)) if (!entry.dir) dst.file(name, await entry.async("nodebuffer"), { createFolders: false });
  fs.writeFileSync(OUT, await dst.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log("wrote", OUT);
});
