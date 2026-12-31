(() => {
  const poems = [
    {
      title: "Sonnet 18",
      author: "William Shakespeare",
      publicDomain: "1609 · Public domain",
      text: `Shall I compare thee to a summer’s day?
Thou art more lovely and more temperate:
Rough winds do shake the darling buds of May,
And summer’s lease hath all too short a date;
Sometime too hot the eye of heaven shines,
And often is his gold complexion dimm'd;
And every fair from fair sometime declines,
By chance or nature’s changing course untrimm'd;
But thy eternal summer shall not fade,
Nor lose possession of that fair thou ow’st;
Nor shall Death brag thou wander’st in his shade,
When in eternal lines to time thou grow’st:
So long as men can breathe or eyes can see,
So long lives this, and this gives life to thee.`,
    },
    {
      title: "Hope is the thing with feathers",
      author: "Emily Dickinson",
      publicDomain: "1891 · Public domain",
      text: `Hope is the thing with feathers
That perches in the soul,
And sings the tune without the words,
And never stops at all,

And sweetest in the gale is heard;
And sore must be the storm
That could abash the little bird
That kept so many warm.

I’ve heard it in the chillest land,
And on the strangest sea;
Yet, never, in extremity,
It asked a crumb of me.`,
    },
    {
      title: "The Red Wheelbarrow",
      author: "William Carlos Williams",
      publicDomain: "1923 · Public domain",
      text: `so much depends
upon

a red wheel
barrow

glazed with rain
water

beside the white
chickens.`,
    },
    {
      title: "In a Station of the Metro",
      author: "Ezra Pound",
      publicDomain: "1913 · Public domain",
      text: `The apparition of these faces in the crowd:
Petals on a wet, black bough.`,
    },
  ];

  const TRUE_FALSE_OPTIONS = [
    { id: "true", text: "True", criteria: "The statement is correct." },
    { id: "false", text: "False", criteria: "The statement is not correct." },
  ];

  const STRESS_OPTIONS = [
    { id: "iambic", text: "Iambic", criteria: "Predominantly unstressed–stressed feet." },
    { id: "trochaic", text: "Trochaic", criteria: "Predominantly stressed–unstressed feet." },
    { id: "anapestic", text: "Anapestic", criteria: "Predominantly two unstressed syllables followed by a stressed syllable." },
    { id: "dactylic", text: "Dactylic", criteria: "Predominantly a stressed syllable followed by two unstressed syllables." },
    { id: "irregular", text: "No single dominant pattern", criteria: "No single foot type accounts for the line best." },
  ];

  const RHYME_SCHEME_OPTIONS = choiceOptions(["ABAB", "ABBA", "ABCB", "AABB", "Irregular"]);

  const FORM_TAGS = [
    "sonnet",
    "villanelle",
    "pantoum",
    "sestina",
    "haiku",
    "free-verse",
  ];

  const OPEN_COUNT_PATTERNS = [
    /^How many syllables does line ([1-9]\d*) contain\?$/i,
    /^How many syllables are in line ([1-9]\d*)\?$/i,
    /^How many syllables are there in line ([1-9]\d*)\?$/i,
    /^What is the syllable count of line ([1-9]\d*)\?$/i,
  ];

  function numericOptions() {
    return Array.from({ length: 16 }, (_, index) => {
      const count = index + 1;
      return { id: String(count), text: String(count), criteria: `The line has ${count} syllables.` };
    });
  }

  function choiceOptions(labels) {
    return labels.map((label, index) => {
      const standard = STRESS_OPTIONS.find((option) => option.text.toLowerCase() === label.toLowerCase());
      return {
        id: /^\d+$/.test(label) ? label : `option_${index + 1}`,
        text: label,
        criteria: standard?.criteria || "",
      };
    });
  }

  function normalizeFormTag(label) {
    const normalized = label.toLowerCase().trim().replace(/[_-]+/g, " ").replace(/\s+/g, " ");
    if (["english sonnet", "shakespearean sonnet"].includes(normalized)) return "sonnet";
    return FORM_TAGS.find((tag) => tag.replace("-", " ") === normalized) || null;
  }

  function matchingFormTags(text) {
    const normalized = text.toLowerCase().replace(/[_-]+/g, " ");
    return FORM_TAGS.filter((tag) => {
      const display = tag.replace("-", " ");
      return new RegExp(`\\b${display}\\b`, "i").test(normalized);
    });
  }

  function isFormTagQuestion(question) {
    if (/^(?:Which|What)\b.*\b(?:form|kind|type)\b.*\?$/i.test(question)) return true;
    return /^(?:Is|Does|Would|Could|Should|Can)\b.*\?$/i.test(question)
      && matchingFormTags(question).length > 0;
  }

  function bracketedChoice(question) {
    const match = question.match(/\s*\[([^\]]+)]\s*$/);
    if (!match) return null;
    const text = question.slice(0, match.index).trim();
    const labels = match[1].split(/[,|]/).map((label) => label.trim()).filter(Boolean);
    if (!text || labels.length < 2 || labels.length > 16) return null;
    return { type: "choice", text, options: choiceOptions(labels) };
  }

  function buildQuestion(question) {
    const key = `homepage_${Date.now()}`;
    const custom = bracketedChoice(question);
    if (custom) {
      const tags = custom.options.map((option) => normalizeFormTag(option.text));
      if (tags.every(Boolean)) {
        return { key, route: "tags", text: custom.text, tags: [...new Set(tags)] };
      }
      return { key, ...custom };
    }

    for (const pattern of OPEN_COUNT_PATTERNS) {
      const match = question.match(pattern);
      if (match) {
        return {
          key,
          type: "choice",
          text: `How many syllables are in line ${match[1]}?`,
          options: numericOptions(),
        };
      }
    }

    if (/^(?:Which|What) stress pattern .*\?$/i.test(question)) {
      return { key, type: "choice", text: question, options: STRESS_OPTIONS };
    }
    if (/\brhyme (?:scheme|pattern)\b/i.test(question)) {
      return { key, type: "choice", text: question, options: RHYME_SCHEME_OPTIONS };
    }
    if (isFormTagQuestion(question)) {
      const matches = matchingFormTags(question);
      return {
        key,
        route: "tags",
        text: question,
        tags: matches.length ? matches : FORM_TAGS,
      };
    }
    return { key, type: "noul", text: question, options: TRUE_FALSE_OPTIONS };
  }

  const poemTitle = document.querySelector("#poem-title");
  const poemAuthor = document.querySelector("#poem-author");
  const poemRights = document.querySelector("#poem-rights");
  const poemText = document.querySelector("#poem-text");
  const newPoemButton = document.querySelector("#new-poem");
  const chatLog = document.querySelector("#chat-log");
  const form = document.querySelector("#question-form");
  const questionInput = document.querySelector("#question-input");
  const askButton = document.querySelector("#ask-button");

  if (!form || !chatLog || !poemText) return;

  let currentIndex = -1;
  let activeController = null;
  let pending = false;

  function addMessage(kind, text) {
    const message = document.createElement("div");
    message.className = `turco-chat-message turco-chat-message--${kind}`;
    message.textContent = text;
    chatLog.append(message);
    chatLog.scrollTop = chatLog.scrollHeight;
    return message;
  }

  function formatPercent(value) {
    return Number.isFinite(value) ? `${Math.round(value * 100)}%` : "—";
  }

  function addAnswer(prediction, question) {
    const predicted = String(prediction.predicted || "Unknown");
    const optionText = question.options.find((option) => option.id === prediction.predicted)?.text;
    const label = optionText || predicted.charAt(0).toUpperCase() + predicted.slice(1);
    const confidence = prediction.probabilities?.[prediction.predicted];
    const message = addMessage("assistant", "");

    const answer = document.createElement("strong");
    answer.className = "turco-chat-message__answer";
    const answerLabel = prediction.evidence?.rule === "syllable_count" && prediction.question_type === "choice" ? `${label} syllables` : label;
    answer.textContent = `${answerLabel} · ${formatPercent(confidence)}`;
    message.append(answer);

    const meta = document.createElement("small");
    meta.className = "turco-chat-message__meta";
    const evidence = prediction.evidence;
    if (prediction.answer_source === "analyzer" && evidence) {
      const comparison = evidence.stated_syllables === undefined ? "" : `; the question stated ${evidence.stated_syllables}`;
      meta.textContent = `Analyzer evidence · Line ${evidence.line} has ${evidence.observed_syllables} syllables${comparison}.`;
    } else {
      const probabilities = Object.entries(prediction.probabilities || {})
        .map(([id, value]) => {
          const text = question.options.find((option) => option.id === id)?.text || id;
          return `${text} ${formatPercent(value)}`;
        })
        .join(" · ");
      meta.textContent = probabilities ? `Calibrated model reading · ${probabilities}` : "Model reading";
    }
    message.append(meta);
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function displayTag(tag) {
    return tag.replace(/-/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
  }

  function addTagAnswer(result) {
    const accepted = (result.predictions || []).filter((item) => item.accepted);
    const primary = accepted[0];
    const message = addMessage("assistant", "");
    const answer = document.createElement("strong");
    answer.className = "turco-chat-message__answer";
    answer.textContent = primary
      ? `${displayTag(primary.tag)} · ${formatPercent(primary.probability)}`
      : "Other or irregular · —";
    message.append(answer);

    const meta = document.createElement("small");
    meta.className = "turco-chat-message__meta";
    const probabilities = (result.predictions || [])
      .map((item) => `${displayTag(item.tag)} ${formatPercent(item.probability)}`)
      .join(" · ");
    meta.textContent = probabilities
      ? `M7 canonical tag reading · ${probabilities}`
      : "No tag predictions returned";
    message.append(meta);
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function setPending(value) {
    pending = value;
    askButton.disabled = value;
    askButton.setAttribute("aria-label", value ? "Reading the poem" : "Send question");
  }

  function resetConversation() {
    chatLog.replaceChildren();
    addMessage(
      "assistant",
      `You’re reading “${poems[currentIndex].title}.” Ask about its structure and I’ll choose the answer format automatically.`,
    );
  }

  function choosePoem() {
    activeController?.abort();
    activeController = null;
    setPending(false);

    let nextIndex = Math.floor(Math.random() * poems.length);
    if (nextIndex === currentIndex) nextIndex = (nextIndex + 1) % poems.length;
    currentIndex = nextIndex;
    const poem = poems[currentIndex];

    poemTitle.textContent = poem.title;
    poemAuthor.textContent = poem.author;
    poemRights.textContent = poem.publicDomain;
    poemText.textContent = poem.text;
    questionInput.value = "";
    resetConversation();
  }

  async function askQuestion(question, requestQuestion = buildQuestion(question), showUser = true) {
    if (pending) return;
    const poem = poems[currentIndex];
    if (showUser) addMessage("user", question);
    questionInput.value = "";

    const controller = new AbortController();
    activeController = controller;
    setPending(true);
    const pendingMessage = addMessage("assistant", "Reading the structure…");

    try {
      const tagRoute = requestQuestion.route === "tags";
      const response = await fetch(tagRoute ? "/v1/tags" : "/v1/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify(tagRoute ? {
          poem: poem.text,
          request: requestQuestion.text,
          tags: requestQuestion.tags,
        } : {
          poem: poem.text,
          questions: [requestQuestion],
        }),
      });
      if (!response.ok) throw new Error(`Turco returned ${response.status}`);
      const result = await response.json();
      if (tagRoute) {
        if (!Array.isArray(result.predictions)) throw new Error("Turco returned no tag predictions");
        pendingMessage.remove();
        addTagAnswer(result);
        return;
      }
      const prediction = result.predictions?.[0];
      if (!prediction) throw new Error("Turco returned no prediction");
      pendingMessage.remove();
      addAnswer(prediction, requestQuestion);
    } catch (error) {
      if (error.name === "AbortError") return;
      pendingMessage.remove();
      const message = addMessage(
        "assistant",
        "I couldn’t complete that reading. Please try the question again in a moment.",
        );
      message.classList.add("turco-chat-message--error");
    } finally {
      if (activeController === controller) {
        activeController = null;
        setPending(false);
        questionInput.focus();
      }
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const value = questionInput.value.trim();
    if (!value || pending) return;

    const requestQuestion = buildQuestion(value);
    if (requestQuestion.type === "noul" && /^(?:which|what|how)\b/i.test(value)) {
      addMessage("user", value);
      addMessage(
        "assistant",
        "I can answer that as a comparison. Include the possible answers in your message—for example, [ABAB, ABBA, ABCB]—and I’ll rank them directly.",
      );
      questionInput.value = "";
      questionInput.focus();
      return;
    }
    askQuestion(value, requestQuestion);
  });

  questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  questionInput.addEventListener("input", () => questionInput.setCustomValidity(""));
  newPoemButton.addEventListener("click", choosePoem);
  choosePoem();
})();
