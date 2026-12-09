// Builds results/slides/ask_for_help.pptx from results/slides/figures (made by make_charts.py).
// Run from the repo root:  NODE_PATH=<folder with pptxgenjs> node results/slides/build_deck.js [OUT.pptx]
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const FIG = path.join(__dirname, "figures");
const OUT = process.argv[2] ? path.resolve(process.argv[2]) : path.join(__dirname, "ask_for_help.pptx");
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
  s.addText("The robot’s Q value decides when a human steps in", { x: MARGIN, y: 3.5, w: 12, h: 0.6, fontFace: FONT, fontSize: 26, color: MUTED, margin: 0, isTextBox: true });
  s.addText("[Team names]  ·  599J  ·  December 2026", { x: MARGIN, y: 6.4, w: 12, h: 0.4, fontFace: FONT, fontSize: 16, color: MUTED, margin: 0, isTextBox: true });
  s.addNotes("Interactive imitation usually treats the person as someone who intervenes whenever they like, and then asks how best to learn from that data. We flip it: the robot asks for help, using only the Q function it already has, and the person helps when asked.");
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
    "So the robot asks only when its Q value says it is stuck, and simply clones what the person shows."],
    MARGIN + colW + gap + 0.35, y + 1.0, colW - 0.7, 2.4);
  s.addText("Query the human, don’t just record them.", { x: MARGIN, y: 5.6, w: 12, h: 0.7, fontFace: FONT, fontSize: 30, bold: true, color: INK, margin: 0, isTextBox: true });
  s.addNotes("Other methods treat the intervener as fixed: they step in when they like, and the method adds a new model or loss to decide how to use that data. Reward-DAgger trains a progress model to decide when to ask; RLIF turns interventions into a reward for RL. Our bet: human actions are suboptimal, and cloning them where the robot was already fine can hurt. But people generalize well and rescue bad or unfamiliar states easily. So let the robot ask, only when its Q function says it is stuck, and simply clone what the person shows. No new model, no new loss.");
}

// 3. Method
{
  const s = content("Ask when stuck");
  s.addShape(pres.shapes.RECTANGLE, { x: MARGIN, y: 1.55, w: 5.6, h: 1.55, fill: { color: TINT }, line: { color: TINT } });
  s.addText([
    { text: "Ask when the robot’s Q value stops improving", options: { bold: true, fontSize: 20, breakLine: true } },
    { text: "no new best for 30 steps, or 0.5 below its best", options: { fontSize: 16, color: MUTED } },
  ], { x: MARGIN + 0.3, y: 1.7, w: 5.0, h: 1.3, fontFace: FONT, color: INK, valign: "middle", margin: 0, isTextBox: true });
  bullets(s, ["A “Help me” sign appears; the person takes over, or ignores it.",
    "Every human step is cloned (plain behaviour cloning), on top of RL (RLPD).",
    "No extra model. No extra loss."], MARGIN, 3.45, 5.6, 2.6);
  const g = figure(s, "gif_request_answered.gif", 6.75, 1.55, 6.0, 4.6, "Replay of a Can episode from the person's view: the robot's path, the request, the person's brief takeover, then the robot finishes");
  s.addText("Grey: robot  ·  teal: request showing  ·  blue: person  (Can)", { x: g.x, y: g.y + g.h + 0.1, w: g.w, h: 0.35, fontFace: FONT, fontSize: 13, color: MUTED, margin: 0, isTextBox: true });
  s.addNotes("The rule uses only the critic the robot already has: the Q value of its mean action. If that Q value sets no new best for 30 steps, or sits 0.5 below its best for 3 steps, a 'Help me' sign appears for at least one second. The person can take over or ignore it, and can still step in on their own. Everything the person does is cloned with plain behaviour cloning on top of RLPD. The clip is a real request from a Can session: the request appears, the person takes over briefly, hands back, and the robot finishes.");
}

// 4. Headline
{
  const s = content("More successes per human step");
  s.addText("1.7×", { x: MARGIN, y: 2.4, w: 3.4, h: 1.35, fontFace: FONT, fontSize: 72, bold: true, color: ASK, margin: 0, isTextBox: true });
  s.addText("successes per 1k human steps with asking, vs. without", { x: MARGIN, y: 3.8, w: 3.4, h: 0.8, fontFace: FONT, fontSize: 16, color: MUTED, margin: 0, isTextBox: true });
  figure(s, "1_efficiency.png", 4.6, 1.45, 8.1, 5.3, "Gain from asking: each intervener's successes per 1,000 human steps with asking divided by without, geometric mean over 3 interveners with standard-error bars: Can 1.7, Lift 1.7, both 1.7, all above the no-asking line at 1");
  footnote(s, "Gain per intervener, then geometric mean ± s.e. over 3  ·  Can 30k steps, Lift 10k  ·  one session per intervener and method; order not balanced");
  s.addNotes("Headline: asking gave 1.7 times the successes per thousand human steps on average (geometric mean of each intervener's gain on each task). It never did worse; two of the six gains are small (one intervener on Lift went from 123 to 129, with the robot at 100 percent either way; another on Can from 6 to 7). Interveners work at very different levels (see the backup slide), so the chart averages each intervener's gain rather than the raw numbers. Per intervener: 2.5, 1.6 and 1.2 times on Can; 1.0, 2.5 and 2.0 times on Lift, where the first intervener's robot was already at 100 percent either way. Caveats: one session per intervener per method, and the session order was not balanced.");
}

// 5. Against other methods
{
  const s = content("Against other methods");
  figure(s, "2_methods.png", MARGIN, 1.35, 8.0, 3.7, "Successes per 1,000 human steps relative to BC + RL (no asking), which is 1 by definition. Lift, geometric mean over 3 interveners with standard-error bars: asking 1.7, RLIF 0.39, Reward-DAgger-style 0.65. Can: asking 1.7 (3 interveners), RLIF 0.19 and Reward-DAgger-style 0.13 (1 intervener)");
  figure(s, "3_timing.png", 8.9, 1.35, 3.83, 3.7, "One intervener on Lift, successes per 1,000 human steps: no asking 25, random asking 33, asking when stuck 50");
  bullets(s, ["Asking beat BC + RL on both tasks (×1.7 each); RLIF and Reward-DAgger-style fell below it.",
    "On Can, the RLIF robot never succeeded alone (0 of 180 tries); the person did 78% of all steps.",
    "Right: the same requests at fixed times, not when stuck, gave 33 vs. 50. Timing matters."],
    MARGIN, 5.2, W - 2 * MARGIN, 1.65, 17);
  footnote(s, "*RLIF: the settings all methods share, penalty 1 (Lift) or 10 (Can)  ·  *Reward-DAgger-style: our demo-trained progress model");
  s.addNotes("Successes per thousand human steps, the same measure as the headline. The baseline is BC + RL: RLPD plus cloning every human step, with the person stepping in whenever they like. That is our no-asking condition, and asking adds only the request on top of it. Each bar is relative to the same intervener's BC + RL session, averaged over interveners. On Lift all three interveners ran all four methods, and asking was best for each of them; RLIF was below no asking for all three, and our Reward-DAgger-style version for two of three. On Can all three ran no asking and asking (1.7 times on average); one intervener also ran RLIF and Reward-DAgger-style, so those two bars compare with that intervener's no-asking session. RLIF on Can, with a penalty of 10 so its signal is not tiny next to the shared settings: the person had to step in on every episode and did 78 percent of all steps, and the robot alone succeeded in none of 180 tries (30 at each checkpoint from 20k to 30k steps). Its critic also overestimated: its Q values stayed positive even though every reward was zero or negative. Reward-DAgger needs an image-and-language progress model we can't run, so we trained a small one on the demos; on Can at this can position it collapsed. The right chart is one intervener on Lift and is the key control: the same requests as in the asking session, replayed at the same times but not tied to the robot being stuck. That gave 33 successes per thousand human steps against 50, even though it was this person's fifth Lift session, so when the robot asks matters, not just that it asks.");
}

// 6. How takeovers changed
{
  const s = content("How takeovers changed (Can)");
  figure(s, "13_all_takeovers.gif", MARGIN, 1.35, 8.25, 3.95, "Animation of every Can takeover of the three interveners, started together on the person's view of the scene, no asking beside asking. Each person's hand is a dot that disappears at the hand-back. With asking the dots vanish sooner: at 3 seconds 22 percent are still in control against 42 percent. At the end, 71 percent against 54 percent handed back before lifting the can, and 7 percent against 15 percent finished the task themselves");
  figure(s, "4_value_phases.png", 9.1, 1.35, 3.63, 3.85, "Robot Q value percentile before, during and after takeovers on Can, mean over 3 interveners with standard-error bars: no asking 34, 42, 56; asking 32, 36, 46");
  bullets(s, ["Every takeover, started together: with asking, people handed back sooner, mostly before lifting the can (3 s in: 22% vs. 42% still in control).",
    "People step in when the robot Q value is low; with asking, they hand back at a lower Q value."],
    MARGIN, 5.4, W - 2 * MARGIN, 1.45, 17);
  footnote(s, "Left: all 767 takeovers of 3 interveners; dot: hand, ring: can off the table; % = mean of 3  ·  Right: percentile of recent robot Q values, mean ± s.e.");
  s.addNotes("Left: every takeover from the six Can sessions, all started together at zero seconds on the view the person saw. Each dot is the person's hand while they are in control; a ring is the can when it is off the table; a dot disappears when that person hands back. Watch the asking side empty faster: three seconds in, 22 percent of takeovers are still going against 42 percent. By the end, 71 percent against 54 percent were handed back before the can was lifted, and the person finished the task themselves in 7 percent against 15 percent. Percentages are the mean of the three interveners, and every moment goes the same way for each of them, though one intervener changed little (31 against 30 percent still in control at three seconds). Where people help does not change: both sides start at the can. Whether the robot then finished on its own is mixed: more often for two interveners, less often for the third, so don't claim it. Right: takeovers start when the robot's Q value is low, around the 33rd percentile, in both modes. With asking, people hand back at a lower Q value (46th percentile against 56th), that is, earlier in the recovery.");
}

// 7. Where help goes
{
  const s = content("Where help goes (Can)");
  figure(s, "5_help_when_fine.png", MARGIN, 1.35, 5.8, 3.9, "Share of takeovers that started while the robot Q value was in the top half of its recent values, mean over 3 interveners: no asking 42 percent, asking 32 percent");
  figure(s, "6_unfamiliar.png", 6.93, 1.35, 5.8, 3.9, "Distance to past robot states, mean over 3 interveners: no asking, robot steps 3.1 cm and where help started 4.0 cm; asking 2.5 and 3.7 cm");
  bullets(s, ["By design, asking moves help to moments when the robot Q value is low: takeovers at high-Q moments fell from 42% to 32%."],
    MARGIN, 5.45, 5.8, 1.4, 17);
  bullets(s, ["A check that doesn’t use Q: help starts in states farther from anything the robot did recently than its usual steps are."],
    6.93, 5.45, 5.8, 1.4, 17);
  footnote(s, "High Q: top half of recent robot Q values  ·  Distance: to the nearest robot-driven state in the past 2k steps  ·  mean ± s.e.");
  s.addNotes("Left: the share of takeovers that began while the robot's Q value was in the top half of its recent values, that is, while it was doing fine by its Q value. It fell for all three interveners (38 to 33, 49 to 33 and 38 to 31 percent). Be upfront: the asking rule uses this same Q value, so part of this drop is the rule doing what it is designed to do. It shows that asking pulls help toward low-Q moments, not independent proof that the robot was in trouble. Right is the check that does not use Q: for each takeover start, the distance to the nearest state the robot drove itself in the previous 2,000 steps. With asking, help started farther out than the robot's usual steps for all three interveners; without asking, for two of three. These are the unfamiliar states people are good at rescuing, and cloning there adds what the robot lacks. The random-asking control on the previous slide is the other evidence that does not use Q.");
}

// 8. Lift + takeaway
{
  const s = content("Lift: less help, robot as good");
  figure(s, "7_lift_less_help.png", MARGIN, 1.35, 7.4, 3.6, "Lift, mean over 3 interveners with standard-error bars: takeovers per episode 0.79 without asking, 0.47 with asking; robot alone at 10k steps 92 and 99 percent");
  bullets(s, ["Lift is simple, so the robot Q value separates good and bad states poorly: where people helped barely changed (56% → 53% at high-Q moments).",
    "Instead, people stepped in less often, and the robot alone was as good or better."],
    8.35, 1.6, 4.4, 3.4, 17);
  s.addShape(pres.shapes.RECTANGLE, { x: MARGIN, y: 5.3, w: W - 2 * MARGIN, h: 1.45, fill: { color: TINT }, line: { color: TINT } });
  s.addText([
    { text: "Ask only when stuck, then simply clone.", options: { bold: true, fontSize: 28, breakLine: true } },
    { text: "Next: learn when and how to ask each person.", options: { fontSize: 18, color: MUTED } },
  ], { x: MARGIN + 0.35, y: 5.4, w: W - 2 * MARGIN - 0.7, h: 1.25, fontFace: FONT, color: INK, valign: "middle", margin: 0, isTextBox: true });
  s.addNotes("On Lift the task is simple enough that the robot's Q value separates good and bad states poorly, so the share of takeovers at high-Q moments barely moved (56 to 53 percent). There the gain came from people stepping in less often: 0.79 to 0.47 takeovers per episode on average (per intervener 0.25 to 0.26, 1.02 to 0.39 and 1.11 to 0.75). And the robot alone, 30 tries at 10k steps, was as good or better: 92 to 99 percent on average. Takeaway: treat the person as someone to ask, not a fixed source of data. A very simple rule on the robot's Q function already focuses their help where it counts. The open question is how to decide when and how to ask each person.");
}

// 9. Backup: heatmaps
{
  const s = content("Backup: heatmaps (Can)");
  figure(s, "9_help_heatmap.png", MARGIN, 1.5, W - 2 * MARGIN, 4.0, "Three heatmaps, side view from the can to the bin, all three interveners: where the robot asked, and where people's hands were while in control without and with asking; all concentrate at the can");
  bullets(s, ["The robot’s requests and people’s help both concentrate at the can: picking it up is the hard part."], MARGIN, 5.6, W - 2 * MARGIN, 0.8, 17);
  footnote(s, "All three interveners pooled  ·  shade: share of steps (or requests) in each cell");
  s.addNotes("Backup if asked where the robot asks. Requests and help both sit at the can, the grasp, which is where the robot is weakest.");
}

// Backup: example takeovers as a timeline
{
  const s = content("Backup: example takeovers (Can)");
  figure(s, "8_takeover_examples.png", MARGIN, 1.4, W - 2 * MARGIN, 4.1, "24 example takeovers per mode, 8 per intervener evenly spaced from shortest to longest, each a bar coloured by where the can was. No asking: longer bars, more lifting and carrying over the bin, 4 end with the person finishing the task. Asking: mostly short bars with the can still on the table, 1 ends with the person finishing");
  bullets(s, ["Each bar is one takeover. With asking, most were short and ended with the can still on the table."], MARGIN, 5.65, W - 2 * MARGIN, 0.8, 17);
  footnote(s, "8 takeovers per intervener and mode, evenly spaced from shortest to longest  ·  tick: the person finished the task");
  s.addNotes("The same change as slide 6, as a timeline: examples picked by a fixed rule, each bar as long as the person kept control, coloured by where the can was.");
}

// Backup: takeover changes averaged over interveners
{
  const s = content("Backup: takeovers, averaged (Can)");
  figure(s, "12_takeover_summary.png", MARGIN, 1.5, W - 2 * MARGIN, 3.9, "Can takeovers, no asking vs. asking, mean over 3 interveners with standard-error bars: steps per takeover 52 vs. 34; handed back before lifting the can 54 vs. 71 percent; person finished the task 15 vs. 7 percent");
  bullets(s, ["All three moved the same way for each intervener."], MARGIN, 5.6, W - 2 * MARGIN, 0.8, 17);
  footnote(s, "Steps: median per takeover  ·  Before lifting: can still on the table at hand-back  ·  Finished: the takeover ended in success  ·  mean ± s.e. over 3");
  s.addNotes("Per intervener: median steps 52 to 36, 40 to 30 and 65 to 37; handed back before lifting 41 to 76, 61 to 65 and 62 to 71 percent; person finished the task 15 to 2, 12 to 10 and 16 to 11 percent.");
}

// 10. Backup: every intervener separately
{
  const s = content("Backup: each intervener");
  figure(s, "10_per_intervener.png", MARGIN, 1.5, 5.95, 3.9, "Successes per 1,000 human steps for each intervener, no asking then asking: #1 Can 22 and 54, #2 Can 9 and 15, #3 Can 6 and 7, #1 Lift 123 and 129, #2 Lift 32 and 78, #3 Lift 25 and 50");
  figure(s, "11_methods_per_intervener.png", 6.78, 1.5, 5.95, 3.9, "Successes per 1,000 human steps on Lift for each intervener: no asking, asking, RLIF, Reward-DAgger-style: #1 123, 129, 17, 30; #2 32, 78, 17, 38; #3 25, 50, 19, 23");
  bullets(s, ["Interveners work at very different levels; asking never did worse for any of them."], MARGIN, 5.6, W - 2 * MARGIN, 0.8, 17);
  footnote(s, "#1–#3: the three interveners, numbered the same in both charts  ·  successes per 1k human steps");
  s.addNotes("Backup for the averaged charts. Raw numbers per intervener: the levels differ by up to 20 times between people, which is why the main slides average each intervener's gain instead of the raw numbers.");
}

// Rewrite the zip without folder entries: Google Drive and other cloud services fail to open files that have them.
pres.write({ outputType: "nodebuffer" }).then(async (buf) => {
  const JSZip = require("jszip");
  const src = await JSZip.loadAsync(buf), dst = new JSZip();
  for (const [name, entry] of Object.entries(src.files)) if (!entry.dir) dst.file(name, await entry.async("nodebuffer"), { createFolders: false });
  fs.writeFileSync(OUT, await dst.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log("wrote", OUT);
});
