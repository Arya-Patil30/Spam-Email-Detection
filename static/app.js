/**
 * Frontend JavaScript for Spam Email Detection & History System
 */

document.addEventListener('DOMContentLoaded', () => {
  // Elements for Detector Page
  const emailText = document.getElementById('emailText');
  const kValue = document.getElementById('kValue');
  const kDisplay = document.getElementById('kDisplay');
  const btnAnalyze = document.getElementById('btnAnalyze');
  const btnClear = document.getElementById('btnClear');
  const spinner = document.getElementById('spinner');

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
  const quickHistoryList = document.getElementById('quickHistoryList');

  // Real-world Presets (including OTP and Modern Phishing)
  const presets = {
    'ham-otp': "Your OTP for Amazon login is 482910. Valid for 10 minutes. Do not share with anyone.",
    'ham-bank': "HDFC Bank Alert: 938472 is your OTP for transaction of Rs 2,500 at Swiggy. Valid for 5 minutes. Never share OTP with anyone.",
    'ham-meeting': "Hi team, please join the Google Meet link at 10:00 AM for our daily standup. Make sure to update your Jira tickets beforehand.",
    'spam-phishing': "URGENT SECURITY ALERT! Your Bank of America online banking account has been temporarily restricted. Verify your password immediately at http://secure-bank-login.xyz/verify",
    'spam-prize': "CONGRATULATIONS! Your mobile number was selected as the 2026 International Lottery winner of $500,000 USD! Click here to claim your cash award.",
    'spam-crypto': "Earn passive income! Invest $200 in our automated Bitcoin trading bot and receive $3,500 every 24 hours. 100% guaranteed returns. Join Telegram now!"
  };

  // 1. Preset button handler
  document.querySelectorAll('.btn-preset').forEach(btn => {
    btn.addEventListener('click', () => {
      const type = btn.getAttribute('data-type');
      if (presets[type] && emailText) {
        emailText.value = presets[type];
        emailText.focus();
        analyzeEmail();
      }
    });
  });

  // 2. K Slider
  if (kValue && kDisplay) {
    kValue.addEventListener('input', () => {
      kDisplay.textContent = kValue.value;
    });
  }

  // 3. Clear button
  if (btnClear && emailText) {
    btnClear.addEventListener('click', () => {
      emailText.value = '';
      if (placeholderState) placeholderState.classList.remove('hidden');
      if (resultContent) resultContent.classList.add('hidden');
      emailText.focus();
    });
  }

  // 4. Analyze button
  if (btnAnalyze) {
    btnAnalyze.addEventListener('click', () => {
      analyzeEmail();
    });
  }

  // 5. Ctrl+Enter shortcut
  if (emailText) {
    emailText.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        analyzeEmail();
      }
    });
  }

  async function analyzeEmail() {
    if (!emailText) return;
    const text = emailText.value.trim();
    if (!text) {
      alert("Please enter some email or message text first!");
      emailText.focus();
      return;
    }

    const k = kValue ? (parseInt(kValue.value, 10) || 5) : 5;
    const btnText = btnAnalyze.querySelector('.btn-text');

    btnAnalyze.disabled = true;
    if (spinner) spinner.classList.remove('hidden');
    if (btnText) btnText.textContent = "Analyzing...";

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, k })
      });

      const resData = await response.json();
      if (!response.ok) {
        throw new Error(resData.error || "Prediction failed.");
      }

      renderResults(resData.data);
      loadQuickHistory();
    } catch (err) {
      alert("Error: " + err.message);
    } finally {
      btnAnalyze.disabled = false;
      if (spinner) spinner.classList.add('hidden');
      if (btnText) btnText.textContent = "Detect Spam";
    }
  }

  function renderResults(data) {
    if (!placeholderState || !resultContent) return;

    placeholderState.classList.add('hidden');
    resultContent.classList.remove('hidden');

    const isSpam = data.is_spam;
    const isOtp = data.is_otp_verified;

    // Verdict Banner
    verdictBanner.className = 'verdict-banner ' + (isSpam ? 'spam-verdict' : 'ham-verdict');
    verdictIcon.textContent = isSpam ? '🚨' : (isOtp ? '🔑' : '✅');
    
    if (isSpam) {
      verdictTitle.textContent = 'SPAM DETECTED';
      verdictDesc.textContent = 'This email matches suspicious spam patterns or phishing markers.';
    } else if (isOtp) {
      verdictTitle.textContent = 'LEGITIMATE (AUTHENTICATION / OTP)';
      verdictDesc.textContent = 'Verified as a genuine OTP, security code, or transaction notification.';
    } else {
      verdictTitle.textContent = 'LEGITIMATE EMAIL (HAM)';
      verdictDesc.textContent = 'This email appears safe and legitimate.';
    }
    confidenceVal.textContent = `${data.confidence_pct}%`;

    // Probability Bars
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
      keywordTags.innerHTML = '<span class="helper-text">No distinctive keywords.</span>';
    }

    // Nearest Neighbors
    if (kNeighborsCount) kNeighborsCount.textContent = data.neighbors ? data.neighbors.length : 0;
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
            <span class="neighbor-sim">Cosine Similarity: ${n.similarity_pct}%</span>
          </div>
          <p class="neighbor-snippet">"${escapeHtml(n.snippet)}"</p>
        `;
        neighborList.appendChild(item);
      });
    }
  }

  // Load Quick History on Detector Page
  async function loadQuickHistory() {
    if (!quickHistoryList) return;
    try {
      const resp = await fetch('/api/history?limit=4');
      const data = await resp.json();
      if (data.history && data.history.length > 0) {
        quickHistoryList.innerHTML = '';
        data.history.forEach(item => {
          const card = document.createElement('div');
          card.className = 'quick-scan-card';
          const badgeClass = item.is_spam ? 'badge-spam' : 'badge-ham';
          const badgeText = item.is_spam ? '🚨 SPAM' : '✅ HAM';
          
          card.innerHTML = `
            <div style="display: flex; justify-content: space-between; align-items: center;">
              <span class="badge ${badgeClass}">${badgeText}</span>
              <span style="font-size: 0.72rem; color: #64748b;">${item.created_at.slice(11, 16)}</span>
            </div>
            <strong style="font-size: 0.85rem;">${escapeHtml(item.subject)}</strong>
            <p style="font-size: 0.78rem; color: #64748b;">${escapeHtml(item.preview)}</p>
          `;
          quickHistoryList.appendChild(card);
        });
      }
    } catch (e) {
      console.log("Could not load quick history", e);
    }
  }

  if (quickHistoryList) {
    loadQuickHistory();
  }

  // ==========================================
  // HISTORY PAGE & SEARCH BAR INTERACTIVITY
  // ==========================================
  const historySearchInput = document.getElementById('historySearchInput');
  const btnClearSearch = document.getElementById('btnClearSearch');
  const historyListContainer = document.getElementById('historyListContainer');
  const filterPills = document.querySelectorAll('.pill-btn');
  const btnClearAllHistory = document.getElementById('btnClearAllHistory');
  const emailModal = document.getElementById('emailModal');
  const modalEmailText = document.getElementById('modalEmailText');
  const btnModalClose = document.getElementById('btnModalClose');
  const btnModalClose2 = document.getElementById('btnModalClose2');

  let currentFilter = 'all';

  // Real-time Search input listener
  if (historySearchInput) {
    historySearchInput.addEventListener('input', () => {
      const q = historySearchInput.value.trim();
      if (btnClearSearch) {
        btnClearSearch.classList.toggle('hidden', q.length === 0);
      }
      applyHistoryFilters();
    });

    if (btnClearSearch) {
      btnClearSearch.addEventListener('click', () => {
        historySearchInput.value = '';
        btnClearSearch.classList.add('hidden');
        applyHistoryFilters();
        historySearchInput.focus();
      });
    }
  }

  // Filter pills click
  if (filterPills.length > 0) {
    filterPills.forEach(pill => {
      pill.addEventListener('click', () => {
        filterPills.forEach(p => p.classList.remove('active'));
        pill.classList.add('active');
        currentFilter = pill.getAttribute('data-filter');
        applyHistoryFilters();
      });
    });
  }

  function applyHistoryFilters() {
    const query = historySearchInput ? historySearchInput.value.toLowerCase().trim() : '';
    const rows = document.querySelectorAll('.history-row');
    let visibleCount = 0;

    rows.forEach(row => {
      const isSpam = row.getAttribute('data-spam') === '1';
      const text = row.innerText.toLowerCase();

      // Check filter type
      let matchesFilter = true;
      if (currentFilter === 'spam' && !isSpam) matchesFilter = false;
      if (currentFilter === 'ham' && isSpam) matchesFilter = false;

      // Check search query
      let matchesSearch = true;
      if (query && !text.includes(query)) {
        matchesSearch = false;
      }

      if (matchesFilter && matchesSearch) {
        row.style.display = 'flex';
        visibleCount++;
      } else {
        row.style.display = 'none';
      }
    });

    const emptyMsg = document.getElementById('emptyHistoryState');
    if (emptyMsg) {
      emptyMsg.style.display = visibleCount === 0 ? 'block' : 'none';
    }
  }

  // Delete Individual History Row
  document.addEventListener('click', async (e) => {
    const btnDel = e.target.closest('.btn-delete-row');
    if (btnDel) {
      const id = btnDel.getAttribute('data-id');
      if (!confirm("Are you sure you want to delete this scan record?")) return;

      try {
        const resp = await fetch(`/api/history/${id}/delete`, { method: 'POST' });
        const res = await resp.json();
        if (res.success) {
          const row = btnDel.closest('.history-row');
          if (row) row.remove();
          applyHistoryFilters();
        }
      } catch (err) {
        alert("Failed to delete record.");
      }
    }

    // View Full Email Modal
    const btnView = e.target.closest('.btn-view-full');
    if (btnView && emailModal && modalEmailText) {
      const fullText = btnView.getAttribute('data-text');
      modalEmailText.textContent = fullText;
      emailModal.classList.remove('hidden');
    }
  });

  // Modal Close
  function closeModal() {
    if (emailModal) emailModal.classList.add('hidden');
  }
  if (btnModalClose) btnModalClose.addEventListener('click', closeModal);
  if (btnModalClose2) btnModalClose2.addEventListener('click', closeModal);
  if (emailModal) {
    emailModal.addEventListener('click', (e) => {
      if (e.target === emailModal) closeModal();
    });
  }

  // Clear All History Button
  if (btnClearAllHistory) {
    btnClearAllHistory.addEventListener('click', async () => {
      if (!confirm("Are you sure you want to clear all history records? This cannot be undone.")) return;

      try {
        const resp = await fetch('/api/history/clear', { method: 'POST' });
        const res = await resp.json();
        if (res.success) {
          window.location.reload();
        }
      } catch (err) {
        alert("Failed to clear history.");
      }
    });
  }

  function escapeHtml(text) {
    if (!text) return '';
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }
});
