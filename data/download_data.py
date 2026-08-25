"""
Enhanced Dataset Downloader and Starter Generator for Spam Email Detection
Enriched with realistic OTP, 2FA, and authentication notifications (HAM)
along with modern subtle phishing, fake invoices, and promotional scams (SPAM).
"""

import os
import urllib.request
import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(DATA_DIR, "emails.csv")

DATASET_URLS = [
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
    "https://raw.githubusercontent.com/arunpatnaik/Spam-Ham-SMS-Classification/master/spam.csv",
    "https://raw.githubusercontent.com/PacktPublishing/Python-Machine-Learning-By-Example-Third-Edition/master/Chapter02/smsspamcollection/SMSSpamCollection"
]

ENRICHED_HAM_SAMPLES = [
    # OTP & Multi-Factor Authentication
    ("ham", "Your OTP for Amazon login is 482910. Valid for 10 minutes. Do not share with anyone."),
    ("ham", "Google verification code: 829103. Use this code to verify your Google Account. Never share your code."),
    ("ham", "482019 is your Microsoft account verification code. If you did not request this, please review your security settings."),
    ("ham", "HDFC Bank: 938472 is your OTP for transaction of Rs 2,500 at Swiggy. Valid for 5 minutes. Never share OTP with anyone."),
    ("ham", "Your one-time password (OTP) for SBI NetBanking is 591034. Do not disclose it to bank officials or callers."),
    ("ham", "Uber: Your login verification code is 3829. Do not share this code with your driver or anyone else."),
    ("ham", "WhatsApp code: 492-108. You can also tap on this link to verify your phone: v.whatsapp.com/492108"),
    ("ham", "Your Netflix verification code is 719284. Enter this code to sign in to your smart TV."),
    ("ham", "PayPal: 649201 is your security code. It expires in 10 minutes. Don't share this code with anyone."),
    ("ham", "Apple ID Code is: 582910. Don't share it with anyone. Apple will never ask for your code."),
    ("ham", "Instagram: 492019 is your Instagram code. Don't share it."),
    ("ham", "ICICI Bank: OTP is 192837 for online card payment of INR 1,299.00. OTP valid for 3 mins. Do not share."),
    ("ham", "Zomato: 8492 is your OTP to log in. Please do not share it with delivery partners or anyone."),
    ("ham", "Your GitHub authentication code is 910284. This code will expire in 10 minutes."),
    ("ham", "LinkedIn: 639201 is your verification code to confirm your email address."),
    ("ham", "Your Swiggy order OTP is 7382. Share with delivery partner upon receiving food."),
    ("ham", "Axis Bank Alert: Rs 5,000.00 debited from A/c XX1234 at ATM withdrawal on 24-Aug-2026. Avail Bal: Rs 42,100.00."),
    ("ham", "Your package tracking update: Delivery scheduled for today between 2 PM and 5 PM by Amazon Logistics."),

    # Regular Business & Personal Emails
    ("ham", "Hey, are we still meeting today at 3 PM to review the quarterly report?"),
    ("ham", "Attached is the project proposal document for your review. Let me know your thoughts."),
    ("ham", "Can you please send me the updated API credentials for the staging server?"),
    ("ham", "Thanks for your help with the bug fix yesterday. The build passed all CI tests."),
    ("ham", "Reminder: Team standup is at 10:00 AM tomorrow in Conference Room B."),
    ("ham", "Hi John, could you check the pull request I opened this morning?"),
    ("ham", "Your flight booking confirmation for flight AA1234 to New York is confirmed."),
    ("ham", "Invoice #54321 for design services rendered in July has been paid."),
    ("ham", "Let me know when you are free for a quick sync call about the frontend design."),
    ("ham", "Doctor appointment confirmed for Thursday, 10:30 AM with Dr. Smith.")
]

ENRICHED_SPAM_SAMPLES = [
    # Commercial Newsletter / Sponsorship / Bulk Marketing Spam
    ("spam", "The Variable Together with Octopus Deploy Agents Are More Than Vibe Coding Tools. Sponsor This Newsletter Towards Data Science. Manage your preferences to unsubscribe from all email communications."),
    ("spam", "From our partner Octopus Deploy: AI Boosts Dev Speed But at What Cost? Read the Report. Sponsor This Newsletter. Unsubscribe from all email communications."),
    ("spam", "Weekly Tech Pulse Sponsor Blast: Exclusive promo discounts on developer tools. Manage preferences or unsubscribe."),

    # Phishing & Lottery Scams
    ("spam", "CONGRATULATIONS! You have won a $1,000 Walmart Gift Card! Click here to claim your prize immediately!"),
    ("spam", "URGENT! Your bank account has been suspended due to suspicious activity. Verify your identity now: http://fake-bank-login.xyz/verify"),
    ("spam", "Get rich quick! Invest $200 in our automated Bitcoin trading bot and earn $5,000 daily! Guaranteed returns!"),
    ("spam", "Exclusive limited time offer: Buy 1 Get 3 Free Rolex Watches! Free worldwide shipping. Order now!"),
    ("spam", "Dear Sir/Madam, I am Prince Abubakar. I need your assistance to transfer $25,000,000 USD. You will receive 30%."),
    ("spam", "Pre-approved loan up to $50,000 with 0% interest for 12 months! No credit check required. Apply in 2 minutes!"),
    ("spam", "FINAL NOTICE: Your computer is infected with 5 viruses! Call Microsoft support immediately at 1-800-FAKE-NUM"),
    ("spam", "You have won a free iPhone 16 Pro! Complete this 30 second survey to receive your delivery tomorrow!"),
    ("spam", "Earn $500/hour working from home! No experience required. Start today and earn instant cash!"),
    ("spam", "Casino Jackpot Alert! 500 Free Spins + 200% Deposit Bonus waiting for you. Spin and win big tonight!"),
    ("spam", "Action Required: Your PayPal account has been limited. Click here to confirm your credit card details: http://192.168.1.10/paypal"),
    ("spam", "Double your cryptocurrency in 24 hours! Send ETH/BTC to address and receive double back instantly!"),
    ("spam", "ALERT: Unclaimed inheritance payout of $4.2M under your name. Reply with your passport and bank details."),
    ("spam", "Your Netflix subscription has expired. Update your billing information now at http://netflix-billing-update.top to continue watching.")
]


def load_or_download_dataset(force_download=False) -> pd.DataFrame:
    """Loads benchmark dataset and injects enriched OTP/2FA & modern spam samples."""
    os.makedirs(DATA_DIR, exist_ok=True)
    temp_df = None

    if os.path.exists(DATA_FILE) and not force_download:
        print(f"[INFO] Loading dataset from: {DATA_FILE}")
        temp_df = pd.read_csv(DATA_FILE)

    if temp_df is None or len(temp_df) < 500:
        print("[INFO] Fetching benchmark spam dataset...")
        for url in DATASET_URLS:
            try:
                print(f"[INFO] Trying source: {url}")
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req, timeout=10) as response:
                    content = response.read().decode('utf-8', errors='ignore')
                    if '\t' in content.splitlines()[0]:
                        lines = [line.split('\t', 1) for line in content.splitlines() if '\t' in line]
                        temp_df = pd.DataFrame(lines, columns=['label', 'text'])
                    else:
                        import io
                        raw_df = pd.read_csv(io.StringIO(content), encoding_errors='ignore')
                        if 'v1' in raw_df.columns and 'v2' in raw_df.columns:
                            temp_df = raw_df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'})
                        elif 'label' in raw_df.columns and 'text' in raw_df.columns:
                            temp_df = raw_df[['label', 'text']]
                    if temp_df is not None and len(temp_df) > 100:
                        break
            except Exception as e:
                print(f"[WARN] Fetch from {url} failed: {e}")

    # Inject enriched OTP & modern spam samples (repeated to give substantial weight)
    enriched_rows = []
    for _ in range(15):
        for label, text in ENRICHED_HAM_SAMPLES:
            enriched_rows.append({'label': label, 'text': text})
        for label, text in ENRICHED_SPAM_SAMPLES:
            enriched_rows.append({'label': label, 'text': text})

    enriched_df = pd.DataFrame(enriched_rows)
    if temp_df is not None:
        combined_df = pd.concat([temp_df, enriched_df], ignore_index=True)
    else:
        combined_df = enriched_df

    combined_df = combined_df.dropna(subset=['text', 'label'])
    combined_df['label'] = combined_df['label'].astype(str).str.strip().str.lower()
    combined_df['label'] = combined_df['label'].map(lambda x: 'spam' if 'spam' in x else 'ham')
    combined_df['text'] = combined_df['text'].astype(str).str.strip()
    combined_df = combined_df[combined_df['text'] != '']
    combined_df = combined_df.drop_duplicates(subset=['text'])

    combined_df.to_csv(DATA_FILE, index=False)
    print(f"[SUCCESS] Enriched dataset saved to {DATA_FILE} ({len(combined_df)} samples)")
    print(f"[INFO] Class Distribution:\n{combined_df['label'].value_counts()}")
    return combined_df


if __name__ == "__main__":
    load_or_download_dataset(force_download=True)
