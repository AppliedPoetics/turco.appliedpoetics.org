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

  function addAnswer(prediction) {
    const predicted = String(prediction.predicted || "Unknown");
    const label = predicted.charAt(0).toUpperCase() + predicted.slice(1);
    const confidence = prediction.probabilities?.[prediction.predicted];
    const message = addMessage("assistant", "");

    const answer = document.createElement("strong");
    answer.className = "turco-chat-message__answer";
    answer.textContent = `${label} · ${formatPercent(confidence)}`;
    message.append(answer);

    const meta = document.createElement("small");
    meta.className = "turco-chat-message__meta";
    const evidence = prediction.evidence;
    if (prediction.answer_source === "analyzer" && evidence) {
      meta.textContent = `Analyzer evidence · Line ${evidence.line} has ${evidence.observed_syllables} syllables; the question stated ${evidence.stated_syllables}.`;
    } else {
      const probabilities = Object.entries(prediction.probabilities || {})
        .map(([id, value]) => `${id} ${formatPercent(value)}`)
        .join(" · ");
      meta.textContent = probabilities ? `Calibrated model reading · ${probabilities}` : "Model reading";
    }
    message.append(meta);
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function setPending(value) {
    pending = value;
    askButton.disabled = value;
    askButton.textContent = value ? "Reading…" : "Ask";
  }

  function resetConversation() {
    chatLog.replaceChildren();
    addMessage(
      "assistant",
      `You’re reading “${poems[currentIndex].title}.” Ask a yes/no question about its syllables, stress, rhyme, repetition, or form.`,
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

  async function askQuestion(question) {
    if (pending) return;
    const poem = poems[currentIndex];
    addMessage("user", question);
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
          questions: [{
            key: `homepage_${Date.now()}`,
            type: "noul",
            text: question,
            options: [
              { id: "true", text: "True", criteria: "The statement is correct." },
              { id: "false", text: "False", criteria: "The statement is not correct." },
            ],
          }],
        }),
      });
      if (!response.ok) throw new Error(`Turco returned ${response.status}`);
      const result = await response.json();
      const prediction = result.predictions?.[0];
      if (!prediction) throw new Error("Turco returned no prediction");
      pendingMessage.remove();
      addAnswer(prediction);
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
    const question = questionInput.value.trim();
    if (question) askQuestion(question);
  });

  questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  starterButtons.forEach((button) => {
    button.addEventListener("click", () => {
      questionInput.value = button.dataset.question || "";
      questionInput.focus();
    });
  });

  newPoemButton.addEventListener("click", choosePoem);
  choosePoem();
})();
