"""
=============================================================================
                      TEST YOUR OWN EMAIL HERE
=============================================================================
Instructions:
1. Paste your email Subject and Body inside the MY_EMAIL_TEXT variable below.
2. Run this file in your terminal:
      python test_my_email.py
=============================================================================
"""

import sys

# Ensure UTF-8 output on Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from predict import predict_email

# ============================================================================
# 👉 PASTE YOUR EMAIL TEXT BELOW (BETWEEN THE TRIPLE QUOTES """ ... """)
# ============================================================================
MY_EMAIL_TEXT = """
The Variable
Together with
Octopus Deploy
Agents Are More Than Vibe Coding Tools
The level of attention coding assistants have attracted in the past couple of years could easily lead you to think that's all agentic AI is about. It's certainly a dominant use case, but there's a lot more to agents than code.

To illustrate the point, this week we selected several compelling articles on agentic workflows that go beyond merely copy-and-pasting outputs into your IDE. Data querying, budget tracking, and personal-assistant tasks are just some of the ideas our authors propose — let's explore them together.

Before jumping in: if you enjoy the Variable, check out our friends over at roadmap.sh. They've got great resources for those looking to advance their careers in tech, including a very useful AI weekly newsletter. 

From our partner, Octopus Deploy: AI Boosts Dev Speed — But at What Cost?
Read the Report

How to Apply Coding Agents to Non-Programming Tasks. Read More

How Claude Helped Me Build My $200k+ ML Resume, by Egor Howell
How to Build CLI Agents with Python & Ollama, by Mauro Di Pietro
Register to Join

Contribute to TDS
Why not share your ideas on TDS and join our Author Payment Program while you're at it? It's time to send us your draft.
Submit Your Article

Sponsor This Newsletter
Towards Data Science
1111 6th Ave Ste 550, PMB 50938, San Diego, CA 92101-5211

We’re here to deliver the content that truly matters to you! Manage your preferences to receive what captivates your interest. But if you ever need a break, you can unsubscribe from all email communications—though we’d really miss you!
"""
# ============================================================================


def main():
    print("\n" + "=" * 65)
    print("           SPAM DETECTOR - CUSTOM EMAIL TEST")
    print("=" * 65)
    print(f"\n[INPUT EMAIL PREVIEW]:\n{MY_EMAIL_TEXT.strip()[:200]}...\n")

    # Run detection
    result = predict_email(MY_EMAIL_TEXT, k=5)

    is_spam = result['is_spam']
    verdict = "[SPAM]" if is_spam else "[HAM / NOT SPAM]"
    
    print("=" * 65)
    print(f"  RESULT: {verdict}")
    print("=" * 65)
    print(f"  * Verdict:           {verdict}")
    print(f"  * Confidence:        {result['confidence_pct']}%")
    print(f"  * Spam Probability:  {result['spam_probability_pct']}%")
    print(f"  * Ham Probability:   {result['ham_probability_pct']}%")

    if result['keywords']:
        print("\n  Informative Keywords Found:")
        for kw in result['keywords'][:6]:
            print(f"    - '{kw['word']}' (weight: {kw['tfidf_weight']})")

    if result['neighbors']:
        print("\n  Closest Matching Training Emails:")
        for i, n in enumerate(result['neighbors'][:3], 1):
            tag = "SPAM" if n['is_spam'] else "HAM "
            snippet = n['snippet'].encode('ascii', errors='replace').decode('ascii')
            print(f"    [{i}] [{tag}] (Similarity: {n['similarity_pct']}%) -> \"{snippet}\"")

    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()