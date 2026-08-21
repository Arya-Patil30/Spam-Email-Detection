/**
 * Frontend JavaScript for Spam Email Detection Web App
 */

document.addEventListener('DOMContentLoaded', () => {
  const emailText = document.getElementById('emailText');
  const kValue = document.getElementById('kValue');
  const kDisplay = document.getElementById('kDisplay');
  const btnAnalyze = document.getElementById('btnAnalyze');
  const btnClear = document.getElementById('btnClear');
  const spinner = document.getElementById('spinner');
  const btnText = btnAnalyze.querySelector('.btn-text');

  const placeholderState = document.getElementById('placeholderState');
  const resultContent = document.getElementById('resultContent');
  
  const verdictBanner = document.getElementById('verdictBanner');
  const verdictIcon = document.getElementById('verdictIcon');
  const verdictTitle = document.getElementById('verdictTitle');
  const verdictDesc = document.getElementById('verdictDesc');
  const confidenceVal = document.getElementById('confidenceVal');

  const spamProbText = document.getElementById('spamProbText');
  const spamProbBar = document.getElementById('spamProbBar');
  const hamProbText = document.getElementById('hamProbText');
  const hamProbBar = document.getElementById('hamProbBar');

  const keywordTags = document.getElementById('keywordTags');
  const neighborList = document.getElementById('neighborList');
  const kNeighborsCount = document.getElementById('kNeighborsCount');

  // Sample Preset Texts
  const presets = {
    'spam-phishing': "URGENT SECURITY ALERT! Your Bank of America online banking account has been temporarily restricted. Verify your password and debit card details immediately by visiting http://login-secure-verify.net/bank to restore access.",
    'spam-prize': "CONGRATULATIONS! Your mobile number won the 2026 International Lottery Prize of $500,000 USD! To claim your cash prize, reply with your full name, home address, and bank account number.",
    'spam-crypto': "Guaranteed passive income! Invest $250 today in our VIP automated Bitcoin algorithm and receive $3,500 every 24 hours. 100% risk free bonus. Join our Telegram group now!",
    'ham-meeting': "Hi team, please find attached the slide deck for our quarterly project review meeting tomorrow at 2:00 PM. Let me know if you have any feedback or want to add topics to the agenda.",
    'ham-order': "Thank you for your purchase from Amazon. Your order #402-9831412 has been shipped with USPS Tracking #9400100000000000000000 and is expected to arrive on Thursday."
  };

  // Preset button clicks
  document.querySelectorAll('.btn-preset').forEach(btn => {
    btn.addEventListener('click', () => {
      const type = btn.getAttribute('data-type');
      if (presets[type]) {
        emailText.value = presets[type];
        emailText.focus();
        analyzeEmail();
      }
    });
  });

  // K slider change
  kValue.addEventListener('input', () => {
    kDisplay.textContent = kValue.value;
  });

  // Clear button
  btnClear.addEventListener('click', () => {
    emailText.value = '';
    placeholderState.classList.remove('hidden');
    resultContent.classList.add('hidden');
    emailText.focus();
  });

  // Analyze button click
  btnAnalyze.addEventListener('click', () => {
    analyzeEmail();
  });

  // Shortcut: Ctrl+Enter or Cmd+Enter to analyze
  emailText.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      analyzeEmail();
    }
  });

  async function analyzeEmail() {
    const text = emailText.value.trim();
    if (!text) {
      alert("Please enter some email text first!");
      emailText.focus();
      return;
    }

    const k = parseInt(kValue.value, 10) || 5;

    // Show loading state
    btnAnalyze.disabled = true;
    spinner.classList.remove('hidden');
    btnText.textContent = "Analyzing...";

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, k })
      });

      const resData = await response.json();

      if (!response.ok) {
        throw new Error(resData.error || "Prediction request failed.");
      }

      renderResults(resData.data);
    } catch (err) {
      alert("Error: " + err.message);
    } finally {
      btnAnalyze.disabled = false;
      spinner.classList.add('hidden');
      btnText.textContent = "Detect Spam";
    }
  }

  function renderResults(data) {
    placeholderState.classList.add('hidden');
    resultContent.classList.remove('hidden');

    const isSpam = data.is_spam;

    // Update Verdict Banner
    verdictBanner.className = 'verdict-banner ' + (isSpam ? 'spam-verdict' : 'ham-verdict');
    verdictIcon.textContent = isSpam ? '🚨' : '✅';
    verdictTitle.textContent = isSpam ? 'SPAM DETECTED' : 'LEGITIMATE EMAIL (HAM)';
    verdictDesc.textContent = isSpam 
      ? 'This email matches suspicious spam characteristics and patterns.' 
      : 'This email appears legitimate and safe.';
    confidenceVal.textContent = `${data.confidence_pct}%`;

    // Probabilities
    spamProbText.textContent = `${data.spam_probability_pct}%`;
    spamProbBar.style.width = `${data.spam_probability_pct}%`;
    hamProbText.textContent = `${data.ham_probability_pct}%`;
    hamProbBar.style.width = `${data.ham_probability_pct}%`;

    // Informative Keywords
    keywordTags.innerHTML = '';
    if (data.keywords && data.keywords.length > 0) {
      data.keywords.forEach(kw => {
        const tag = document.createElement('span');
        tag.className = 'kw-tag';
        tag.innerHTML = `${escapeHtml(kw.word)} <span class="kw-weight">${kw.tfidf_weight}</span>`;
        keywordTags.appendChild(tag);
      });
    } else {
      keywordTags.innerHTML = '<span class="helper-text">No significant keywords identified.</span>';
    }

    // Nearest Neighbors
    kNeighborsCount.textContent = data.neighbors ? data.neighbors.length : 0;
    neighborList.innerHTML = '';
    
    if (data.neighbors && data.neighbors.length > 0) {
      data.neighbors.forEach((n, idx) => {
        const item = document.createElement('div');
        item.className = 'neighbor-item';
        
        const labelClass = n.is_spam ? 'spam' : 'ham';
        const labelText = n.is_spam ? 'Spam' : 'Legit (Ham)';

        item.innerHTML = `
          <div class="neighbor-header">
            <div>
              <strong>#${idx + 1}</strong>
              <span class="neighbor-tag ${labelClass}">${labelText}</span>
            </div>
            <span class="neighbor-sim">Cosine Similarity: ${n.similarity_pct}% (dist: ${n.distance})</span>
          </div>
          <p class="neighbor-snippet">"${escapeHtml(n.snippet)}"</p>
        `;
        neighborList.appendChild(item);
      });
    } else {
      neighborList.innerHTML = '<p class="helper-text">No training neighbors found.</p>';
    }
  }

  function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }
});
