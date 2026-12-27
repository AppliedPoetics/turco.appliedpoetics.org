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
    if (custom) return { key, ...custom };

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
  const starterButtons = document.querySelectorAll("[data-question]");
  const compareButton = document.querySelector("#compare-button");
  const choiceBuilder = document.querySelector("#choice-builder");
  const choiceList = document.querySelector("#choice-list");
  const finishChoices = document.querySelector("#finish-choices");
  const cancelChoices = document.querySelector("#cancel-choices");
  const questionLabel = document.querySelector("#question-label");
  const formHint = document.querySelector("#form-hint");

  if (!form || !chatLog || !poemText) return;

  let currentIndex = -1;
  let activeController = null;
  let pending = false;
  let comparisonMode = "ask";
  let comparisonQuestion = "";
  let comparisonLabels = [];
  let comparisonQuestionShown = false;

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

  function actionLabel() {
    if (comparisonMode === "question") return "Continue";
    if (comparisonMode === "choices") return "Add";
    return "Ask";
  }

  function updateComparisonUI() {
    const content = {
      ask: {
        label: "Your structural question",
        placeholder: "How many syllables are in line 1?",
        hint: "Ask a question, or use Compare answers for guided alternatives. Enter to send · Shift + Enter for a new line.",
      },
      question: {
        label: "Your comparison question",
        placeholder: "Which rhyme scheme fits stanza 1?",
        hint: "Ask what you want to compare. Turco will ask for the alternatives next.",
      },
      choices: {
        label: "Add an answer choice",
        placeholder: "For example, ABAB",
        hint: "Add at least two alternatives, one at a time, then choose Compare these answers.",
      },
    }[comparisonMode];
    questionLabel.textContent = content.label;
    questionInput.placeholder = content.placeholder;
    formHint.textContent = content.hint;
    choiceBuilder.hidden = comparisonMode !== "choices";
    askButton.textContent = pending ? "Reading…" : actionLabel();
    finishChoices.disabled = pending || comparisonLabels.length < 2;
    compareButton.disabled = pending;
  }

  function renderComparisonChoices() {
    choiceList.replaceChildren();
    comparisonLabels.forEach((label, index) => {
      const chip = document.createElement("span");
      chip.className = "turco-live__choice-chip";
      chip.append(document.createTextNode(label));
      const remove = document.createElement("button");
      remove.type = "button";
      remove.setAttribute("aria-label", `Remove ${label}`);
      remove.textContent = "×";
      remove.addEventListener("click", () => {
        comparisonLabels.splice(index, 1);
        renderComparisonChoices();
      });
      chip.append(remove);
      choiceList.append(chip);
    });
    updateComparisonUI();
  }

  function resetComparison() {
    comparisonMode = "ask";
    comparisonQuestion = "";
    comparisonLabels = [];
    comparisonQuestionShown = false;
    choiceList.replaceChildren();
    updateComparisonUI();
  }

  function beginComparisonQuestion() {
    if (pending) return;
    resetComparison();
    comparisonMode = "question";
    questionInput.value = "";
    updateComparisonUI();
    addMessage("assistant", "What would you like to compare? Ask your question, and I’ll collect the possible answers one at a time.");
    questionInput.focus();
  }

  function beginChoiceCollection(question, showQuestion) {
    comparisonQuestion = question;
    comparisonLabels = [];
    comparisonQuestionShown = showQuestion;
    comparisonMode = "choices";
    questionInput.value = "";
    renderComparisonChoices();
    if (showQuestion) addMessage("user", question);
    addMessage("assistant", "What answers should I choose between? Add at least two alternatives, one at a time, then choose Compare these answers.");
    questionInput.focus();
  }

  function addComparisonChoice(label) {
    const duplicate = comparisonLabels.some((item) => item.toLowerCase() === label.toLowerCase());
    if (duplicate || comparisonLabels.length >= 16) {
      questionInput.setCustomValidity(duplicate ? "That alternative is already listed." : "You can compare up to 16 alternatives.");
      questionInput.reportValidity();
      return;
    }
    comparisonLabels.push(label);
    questionInput.value = "";
    renderComparisonChoices();
    questionInput.focus();
  }

  function finishComparison() {
    if (pending || comparisonLabels.length < 2) return;
    const question = comparisonQuestion;
    const requestQuestion = {
      key: `homepage_${Date.now()}`,
      type: "choice",
      text: question,
      options: choiceOptions(comparisonLabels),
    };
    const showQuestion = !comparisonQuestionShown;
    resetComparison();
    askQuestion(question, requestQuestion, showQuestion);
  }

  function cancelComparison() {
    const question = comparisonQuestion;
    resetComparison();
    questionInput.value = question;
    addMessage("assistant", "Comparison canceled. You can edit the question or start a different reading.");
    questionInput.focus();
  }

  function setPending(value) {
    pending = value;
    askButton.disabled = value;
    updateComparisonUI();
  }

  function resetConversation() {
    chatLog.replaceChildren();
    addMessage(
      "assistant",
      `You’re reading “${poems[currentIndex].title}.” Ask a structural question, or choose Compare answers and I’ll guide you through the alternatives.`,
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
    resetComparison();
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
      const response = await fetch("/v1/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          poem: poem.text,
          questions: [requestQuestion],
        }),
      });
      if (!response.ok) throw new Error(`Turco returned ${response.status}`);
      const result = await response.json();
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

    if (comparisonMode === "question") {
      beginChoiceCollection(value, false);
      return;
    }
    if (comparisonMode === "choices") {
      addComparisonChoice(value);
      return;
    }

    const requestQuestion = buildQuestion(value);
    if (requestQuestion.type === "noul" && /^(?:which|what|how)\b/i.test(value)) {
      beginChoiceCollection(value, true);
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

  starterButtons.forEach((button) => {
    button.addEventListener("click", () => {
      resetComparison();
      questionInput.value = button.dataset.question || "";
      questionInput.focus();
    });
  });

  questionInput.addEventListener("input", () => questionInput.setCustomValidity(""));
  compareButton.addEventListener("click", beginComparisonQuestion);
  finishChoices.addEventListener("click", finishComparison);
  cancelChoices.addEventListener("click", cancelComparison);
  newPoemButton.addEventListener("click", choosePoem);
  choosePoem();
})();
