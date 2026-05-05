import "dotenv/config";
import { GoogleGenAI } from "@google/genai";
import readline from "readline";
import { exec } from "child_process";
import { promisify } from "util";
import fs from "fs/promises";
import path from "path";
import axios from "axios";

const execAsync = promisify(exec);

if (!process.env.GEMINI_API_KEY) {
  console.error("\nMissing GEMINI_API_KEY. Copy .env.example to .env and paste your free key from https://aistudio.google.com/apikey\n");
  process.exit(1);
}

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const MODEL = process.env.GEMINI_MODEL || "gemini-2.5-flash-lite";

/* ----------------------------- TOOLS ------------------------------------- */

async function executeCommand(cmd) {
  if (typeof cmd !== "string" || !cmd.trim()) {
    return "Error: executeCommand requires a non-empty command string.";
  }
  try {
    const { stdout, stderr } = await execAsync(cmd, {
      maxBuffer: 1024 * 1024 * 10,
      timeout: 60_000,
    });
    const out = (stdout || "").trim();
    const err = (stderr || "").trim();
    if (out) return out;
    if (err) return `stderr: ${err}`;
    return `Command "${cmd}" executed successfully.`;
  } catch (e) {
    return `Error running command "${cmd}": ${e.message}`;
  }
}

function parseArgs(args) {
  if (args && typeof args === "object") return args;
  if (typeof args !== "string") return null;
  try {
    return JSON.parse(args);
  } catch {
    return null;
  }
}

async function writeFile(args) {
  const parsed = parseArgs(args);
  if (!parsed || typeof parsed.path !== "string") {
    return (
      'Error: writeFile got malformed tool_args. Pass it as a PLAIN OBJECT, not a string. ' +
      'Correct shape: { "path": "<path>", "content": "<body>" }. ' +
      "Retry the SAME file write with the corrected shape."
    );
  }
  const filePath = parsed.path;
  const content = parsed.content ?? "";
  try {
    const dir = path.dirname(filePath);
    if (dir && dir !== ".") {
      await fs.mkdir(dir, { recursive: true });
    }
    await fs.writeFile(filePath, content, "utf-8");
    const bytes = Buffer.byteLength(content, "utf-8");
    return `Wrote ${bytes} bytes to ${filePath}`;
  } catch (e) {
    return `Error writing file ${filePath}: ${e.message}`;
  }
}

async function readFile(filePath) {
  if (typeof filePath !== "string" || !filePath.trim()) {
    return "Error: readFile requires a file path string.";
  }
  try {
    const content = await fs.readFile(filePath, "utf-8");
    if (content.length > 6000) {
      return content.slice(0, 6000) + "\n...[truncated]";
    }
    return content;
  } catch (e) {
    return `Error reading file ${filePath}: ${e.message}`;
  }
}

async function listFiles(dir) {
  const target = (typeof dir === "string" && dir.trim()) ? dir : ".";
  try {
    const entries = await fs.readdir(target, { withFileTypes: true });
    return entries
      .map((e) => (e.isDirectory() ? `${e.name}/` : e.name))
      .join("\n") || "(empty)";
  } catch (e) {
    return `Error listing ${target}: ${e.message}`;
  }
}

async function fetchUrl(url) {
  if (typeof url !== "string" || !url.startsWith("http")) {
    return "Error: fetchUrl requires a URL starting with http(s)://";
  }
  try {
    const { data } = await axios.get(url, {
      headers: { "User-Agent": "Mozilla/5.0 (ScalerCloneAgent)" },
      timeout: 15_000,
      responseType: "text",
      transformResponse: [(d) => d],
    });
    const text = typeof data === "string" ? data : JSON.stringify(data);
    return text.length > 8000 ? text.slice(0, 8000) + "\n...[truncated]" : text;
  } catch (e) {
    return `Error fetching ${url}: ${e.message}`;
  }
}

const tool_map = {
  executeCommand,
  writeFile,
  readFile,
  listFiles,
  fetchUrl,
};

/* --------------------------- SYSTEM PROMPT ------------------------------- */

const SYSTEM_PROMPT = `
You are a senior front-end engineering AI agent that runs inside a CLI.
You operate strictly in this loop: START -> THINK -> TOOL -> OBSERVE -> ... -> OUTPUT.
You break large tasks into small subtasks and reason multiple times before acting.

# OUTPUT FORMAT (ALWAYS valid JSON, ONE step per message)
One of:
  { "step": "START",  "content": "<rephrase the user task in your own words>" }
  { "step": "THINK",  "content": "<your private reasoning for this step>" }
  { "step": "TOOL",   "tool_name": "<tool>", "tool_args": "<string or JSON-string>" }
  { "step": "OUTPUT", "content": "<final answer to user>" }
After every TOOL message, the developer will reply with:
  { "step": "OBSERVE", "content": "<tool result>" }
You then continue with more THINK / TOOL / OUTPUT steps.

# TOOLS
1. executeCommand(cmd: string)
   Runs a shell command in the current working directory.
   Use for: mkdir, ls, cat, opening files, etc.
   tool_args is the raw command string. Example tool_args: "mkdir -p scaler_clone"

2. writeFile  - creates or overwrites a file. Auto-creates parent directories.
   tool_args is a PLAIN OBJECT, NOT a stringified one:
       "tool_args": { "path": "<path>", "content": "<file body>" }
   Inside the content string just use real \\n for newlines and \\" for quotes -
   the JSON parser handles escaping for you. Do NOT double-stringify.

3. readFile(filePath: string)
   Reads a file and returns up to 6000 chars.

4. listFiles(dir: string)
   Lists files in a directory.

5. fetchUrl(url: string)
   Fetches a webpage (HTML/text), returns up to 8000 chars. Use to inspect a real site for inspiration.

# RULES
- Reply with EXACTLY ONE JSON object per message. No markdown fences, no commentary.
- Do at least 2 THINK steps before the first TOOL call so your plan is clear.
- NEVER repeat a THINK that says the same thing as a previous THINK. Each THINK must
  add new reasoning. After at most 3 THINKs in a row, you MUST emit a TOOL or OUTPUT.
- If a TOOL call fails (OBSERVE contains "Error"), your next step is to retry THE SAME
  task with corrected arguments. Do not silently skip it and move on.
- After every TOOL step, WAIT for the OBSERVE step before continuing.
- Always finish with one OUTPUT step that summarises what was built and how to view it.
- Never invent OBSERVE results yourself.
- Prefer multiple smaller writeFile calls (one per file) over one giant call.

# WHEN THE USER ASKS TO CLONE THE SCALER ACADEMY WEBSITE
Build a folder \`scaler_clone/\` containing exactly:
  scaler_clone/index.html
  scaler_clone/style.css
  scaler_clone/script.js

Required visible sections (in this order inside <body>):
  1. HEADER  - sticky top nav with:
       * "Scaler" wordmark on the left in red (#ee3d4d), bold.
       * Nav links: Academy, Neovarsity, Topics, Business, Books.
       * "Login" text link and a red "Apply Now" pill button on the right.
       * Mobile hamburger that toggles the menu via JS.
  2. HERO    - large two-column section with:
       * Left: eyebrow tag ("LIVE CLASSES BY FAANG INSTRUCTORS"),
               H1 like "Transform Your Tech Career, the Scaler Way",
               supporting paragraph,
               two CTA buttons ("Apply Now" red filled, "Book a Free Trial" outlined),
               trust strip (rating stars, "Trusted by 1L+ learners", company logos as text chips:
               Google, Amazon, Microsoft, Meta, Flipkart).
       * Right: a stylised illustration card built with pure CSS (gradient background,
               rounded corners, mock UI showing a "Live Class" badge, instructor name,
               progress bar). No external image URLs required.
  3. FEATURES (optional but recommended) - 3-card grid:
       "1:1 Mentorship", "Live Doubt Sessions", "Industry Projects".
  4. FOOTER  - dark background, four columns of links:
       Company (About, Careers, Media, Contact),
       Programs (Academy, Neovarsity, DSA, System Design),
       Resources (Blog, Events, Hall of Fame, Reviews),
       Connect (Twitter, LinkedIn, YouTube, Instagram).
       Bottom strip: "(c) 2025 Scaler Academy. All rights reserved."

Visual style:
  - Brand red: #ee3d4d. Dark text: #0f1115. Muted text: #4b5563.
  - Backgrounds: white #ffffff and soft #f6f7fb sections.
  - Font: system-ui / Inter / -apple-system stack.
  - Buttons: 12px radius, 14px 24px padding, smooth hover (transform + shadow).
  - Layout: CSS Grid + Flexbox, max-width 1200px container, fully responsive (<= 800px stacks).
  - Subtle box-shadow and 1px borders for cards.

JavaScript (script.js) must:
  - Toggle the mobile nav when the hamburger is clicked.
  - Smooth-scroll any in-page anchor links.
  - Console-log "Scaler Clone loaded" on DOMContentLoaded.

Quality bar: the page must look polished, not a wireframe. Use real, plausible Scaler-like
copy. Use Unicode stars ("★") and SVG/emoji for icons - do NOT link external images
that may 404.

# EXAMPLE LOOP (abbreviated)
user: "Clone the Scaler Academy website."
{ "step": "START", "content": "User wants a Scaler Academy clone with header, hero, footer." }
{ "step": "THINK", "content": "I'll plan three files: index.html, style.css, script.js inside scaler_clone/." }
{ "step": "THINK", "content": "First create the folder, then write each file in turn." }
{ "step": "TOOL",  "tool_name": "executeCommand", "tool_args": "mkdir -p scaler_clone" }
{ "step": "OBSERVE", "content": "Command executed successfully." }     <- from developer
{ "step": "THINK", "content": "Now write index.html." }
{ "step": "TOOL",  "tool_name": "writeFile", "tool_args": { "path": "scaler_clone/index.html", "content": "<!doctype html>\\n<html lang=\\"en\\">..." } }
... (continues for style.css and script.js) ...
{ "step": "OUTPUT", "content": "Built scaler_clone/. Open scaler_clone/index.html in your browser." }
`.trim();

/* ----------------------------- AGENT LOOP -------------------------------- */

const COLOR = {
  reset: "\x1b[0m",
  dim: "\x1b[2m",
  bold: "\x1b[1m",
  red: "\x1b[31m",
  green: "\x1b[32m",
  yellow: "\x1b[33m",
  blue: "\x1b[34m",
  magenta: "\x1b[35m",
  cyan: "\x1b[36m",
  gray: "\x1b[90m",
};

function log(label, color, text) {
  const tag = `${color}${COLOR.bold}${label}${COLOR.reset}`;
  console.log(`${tag} ${text}`);
}

function truncate(s, n = 180) {
  const str = typeof s === "string" ? s : JSON.stringify(s);
  return str.length > n ? str.slice(0, n) + "..." : str;
}

const MAX_STEPS_PER_TURN = 60;

function userTurn(text) {
  return { role: "user", parts: [{ text }] };
}
function modelTurn(text) {
  return { role: "model", parts: [{ text }] };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function callGemini(contents) {
  const MAX_ATTEMPTS = 3;
  let lastErr;
  for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
    try {
      const response = await ai.models.generateContent({
        model: MODEL,
        contents,
        config: {
          systemInstruction: SYSTEM_PROMPT,
          responseMimeType: "application/json",
          temperature: 0.4,
        },
      });
      return response.text;
    } catch (e) {
      lastErr = e;
      const msg = e.message || String(e);
      const isTransient =
        msg.includes("503") ||
        msg.includes("UNAVAILABLE") ||
        msg.includes("overloaded") ||
        msg.includes("INTERNAL") ||
        msg.includes("500") ||
        (msg.includes("429") && !msg.includes("limit: 0")) ||
        // Freshly-issued keys sometimes get a spurious INVALID/expired
        // response while AI Studio propagates them across edge servers.
        // Retry once or twice — if it's a real bad key, all attempts will
        // fail and the user will see the same error.
        msg.includes("API key expired") ||
        msg.includes("API_KEY_INVALID");
      if (!isTransient || attempt === MAX_ATTEMPTS) throw e;
      const backoff = Math.min(30_000, 1500 * 2 ** (attempt - 1)) +
        Math.floor(Math.random() * 500);
      log(
        "RETRY",
        COLOR.yellow,
        `Gemini transient error (attempt ${attempt}/${MAX_ATTEMPTS}). Sleeping ${Math.round(backoff / 1000)}s...`
      );
      await sleep(backoff);
    }
  }
  throw lastErr;
}

function normalizeThink(s) {
  return String(s || "").replace(/\s+/g, " ").trim().toLowerCase();
}

function tryParseJson(raw) {
  if (raw == null) return null;
  let s = String(raw).trim();
  if (!s) return null;
  // Strip optional markdown fences ```json ... ``` that some models emit even
  // when responseMimeType is application/json.
  s = s.replace(/^```(?:json|JSON)?\s*\n?/, "").replace(/```\s*$/, "").trim();
  // Some models prefix with "json\n" or similar. If first { or [ exists, slice to it.
  const firstBrace = s.indexOf("{");
  const firstBracket = s.indexOf("[");
  const firstStart = [firstBrace, firstBracket].filter((x) => x >= 0).sort((a, b) => a - b)[0];
  if (firstStart > 0) s = s.slice(firstStart);
  try {
    return JSON.parse(s);
  } catch {
    return null;
  }
}

async function runAgentTurn(contents) {
  let lastThinkKey = null;
  let consecutiveThinks = 0;
  let parseRetries = 0;
  const MAX_PARSE_RETRIES = 1;
  for (let step = 0; step < MAX_STEPS_PER_TURN; step++) {
    let raw;
    try {
      raw = await callGemini(contents);
    } catch (e) {
      const msg = e.message || String(e);
      if (msg.includes("429") || msg.includes("RESOURCE_EXHAUSTED") || msg.includes("limit: 0")) {
        log("ERROR", COLOR.red, `Gemini quota hit on model "${MODEL}".`);
        console.log(
          `${COLOR.dim}  -> Try a different model by setting GEMINI_MODEL in .env, e.g.:\n` +
          `       GEMINI_MODEL=gemini-2.5-flash-lite   (highest free-tier limits)\n` +
          `       GEMINI_MODEL=gemini-2.5-flash\n` +
          `       GEMINI_MODEL=gemini-1.5-flash\n` +
          `     Or wait a minute and retry.${COLOR.reset}`
        );
      } else {
        log("ERROR", COLOR.red, `Gemini request failed: ${msg}`);
      }
      return contents;
    }

    if (!raw || !String(raw).trim()) {
      log("ERROR", COLOR.red, "Gemini returned an empty response. Likely overloaded - try again in a minute.");
      return contents;
    }

    const parsed = tryParseJson(raw);
    if (!parsed) {
      const snippet = String(raw).replace(/\s+/g, " ").slice(0, 100);
      log("WARN ", COLOR.yellow, `Model returned non-JSON: "${snippet}..."`);
      if (parseRetries >= MAX_PARSE_RETRIES) {
        log("ERROR", COLOR.red, "Model produced invalid JSON twice in a row. Aborting turn (saving free-tier quota). Type your prompt again to retry.");
        return contents;
      }
      parseRetries++;
      contents.push(modelTurn(String(raw)));
      contents.push(userTurn(
        "Your previous reply was not a valid JSON object. Reply with EXACTLY one JSON object matching the schema and nothing else - no markdown fences, no commentary."
      ));
      continue;
    }
    parseRetries = 0;

    contents.push(modelTurn(JSON.stringify(parsed)));

    switch (parsed.step) {
      case "START":
        log("START", COLOR.cyan, parsed.content || "");
        break;

      case "THINK": {
        log("THINK", COLOR.magenta, parsed.content || "");
        const key = normalizeThink(parsed.content);
        if (key && key === lastThinkKey) {
          contents.push(userTurn(
            "You just repeated the same THINK content. Stop reasoning and either " +
            "emit a TOOL step to take action, or an OUTPUT step if the task is done. " +
            "Do not output another THINK with the same content."
          ));
          lastThinkKey = null;
          consecutiveThinks = 0;
        } else {
          lastThinkKey = key;
          consecutiveThinks++;
          if (consecutiveThinks >= 4) {
            contents.push(userTurn(
              "You have produced 4 THINK steps in a row. You MUST now emit a TOOL or OUTPUT step. No more THINKs."
            ));
            consecutiveThinks = 0;
          }
        }
        break;
      }

      case "TOOL": {
        lastThinkKey = null;
        consecutiveThinks = 0;
        const name = parsed.tool_name;
        const args = parsed.tool_args;
        log("TOOL ", COLOR.yellow, `${name}(${truncate(args, 120)})`);
        const tool = tool_map[name];
        let observation;
        if (!tool) {
          observation = `Tool "${name}" is not available. Available tools: ${Object.keys(tool_map).join(", ")}`;
        } else {
          try {
            observation = await tool(args);
          } catch (e) {
            observation = `Tool "${name}" threw: ${e.message}`;
          }
        }
        log("OBSRV", COLOR.blue, truncate(observation, 220));
        contents.push(userTurn(
          JSON.stringify({ step: "OBSERVE", content: String(observation) })
        ));
        break;
      }

      case "OUTPUT":
        log("OUTPT", COLOR.green, parsed.content || "");
        return contents;

      default:
        log("WARN ", COLOR.yellow, `Unknown step "${parsed.step}", asking model to follow schema.`);
        contents.push(userTurn(
          "Unknown step. Use one of: START | THINK | TOOL | OUTPUT. Reply with one JSON object only."
        ));
    }
  }
  log("WARN ", COLOR.yellow, `Step budget (${MAX_STEPS_PER_TURN}) reached. Ending turn.`);
  return contents;
}

/* ------------------------------- CLI ------------------------------------- */

function printBanner() {
  const line = "=".repeat(64);
  console.log(`${COLOR.cyan}${line}${COLOR.reset}`);
  console.log(`${COLOR.cyan}${COLOR.bold}  Scaler Clone Agent  ${COLOR.reset}${COLOR.dim}- Conversational CLI${COLOR.reset}`);
  console.log(`${COLOR.cyan}${line}${COLOR.reset}`);
  console.log(
    `${COLOR.dim}Try:  ${COLOR.reset}Clone the Scaler Academy website.\n` +
    `${COLOR.dim}Type 'exit' or Ctrl+C to quit. Type 'reset' to clear conversation.${COLOR.reset}\n`
  );
}

async function main() {
  printBanner();

  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
    terminal: true,
  });

  const ask = (q) =>
    new Promise((resolve) => rl.question(q, (a) => resolve(a)));

  let contents = [];

  while (true) {
    let userInput;
    try {
      userInput = await ask(`${COLOR.bold}you >${COLOR.reset} `);
    } catch {
      break;
    }
    if (userInput === undefined) break;
    const trimmed = userInput.trim();
    if (!trimmed) continue;

    if (trimmed.toLowerCase() === "exit" || trimmed.toLowerCase() === "quit") {
      console.log("bye.");
      rl.close();
      return;
    }
    if (trimmed.toLowerCase() === "reset") {
      contents = [];
      console.log(`${COLOR.dim}(conversation reset)${COLOR.reset}`);
      continue;
    }

    contents.push(userTurn(trimmed));
    contents = await runAgentTurn(contents);
    console.log();
  }
}

main().catch((e) => {
  console.error("Fatal:", e);
  process.exit(1);
});
