"""
Dataset Downloader and Generator for Spam Email Detection
Downloads the SMS/Email Spam dataset or provides a high-quality starter dataset if offline.
"""

import os
import urllib.request
import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(DATA_DIR, "emails.csv")

# Standard dataset URLs (mirrored for high availability)
DATASET_URLS = [
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
    "https://raw.githubusercontent.com/arunpatnaik/Spam-Ham-SMS-Classification/master/spam.csv",
    "https://raw.githubusercontent.com/PacktPublishing/Python-Machine-Learning-By-Example-Third-Edition/master/Chapter02/smsspamcollection/SMSSpamCollection"
]

FALLBACK_SAMPLES = [
    # Ham emails / messages
    ("ham", "Hey, are we still meeting today at 3 PM to review the quarterly report?"),
    ("ham", "Attached is the project proposal document for your review. Let me know your thoughts."),
    ("ham", "Can you please send me the updated API credentials for the staging server?"),
    ("ham", "Thanks for your help with the bug fix yesterday. The build passed all CI tests."),
    ("ham", "Reminder: Team standup is at 10:00 AM tomorrow in Conference Room B."),
    ("ham", "Hi John, could you check the pull request I opened this morning?"),
    ("ham", "Your flight booking confirmation for flight AA1234 to New York is confirmed."),
    ("ham", "Invoice #54321 for design services rendered in July has been paid."),
    ("ham", "Let me know when you are free for a quick sync call about the frontend design."),
    ("ham", "The package you ordered has been dispatched and is scheduled for delivery on Monday."),
    ("ham", "Please find the weekly sales summary report attached. Great performance this week!"),
    ("ham", "Hi team, please note that the office will be closed on Friday for the holiday."),
    ("ham", "Hey, do you want to grab lunch together around 12:30?"),
    ("ham", "Here is the zoom link for our client demo at 4 PM: https://zoom.us/j/123456789"),
    ("ham", "Your password reset request for your GitHub account was completed successfully."),
    ("ham", "Doctor appointment confirmed for Thursday, 10:30 AM with Dr. Smith."),
    ("ham", "Don't forget to submit your timesheet before end of day Friday."),
    ("ham", "Good morning! Just following up on our discussion regarding the backend migration."),
    ("ham", "The database backup completed successfully at 02:00 UTC with no errors."),
    ("ham", "Can we reschedule our 1:1 meeting to Wednesday afternoon?"),
    ("ham", "Attached are the lecture notes and reading materials for next week's class."),
    ("ham", "Thank you for shopping with us! Your order #987654 is being processed."),
    ("ham", "Hi Alex, please update the ticket status on Jira once testing is complete."),
    ("ham", "Are you available for a code review session this afternoon?"),
    ("ham", "Great job on the presentation today, the client was very impressed."),

    # Spam emails / messages
    ("spam", "CONGRATULATIONS! You have won a $1,000 Walmart Gift Card! Click here to claim your prize immediately!"),
    ("spam", "URGENT! Your bank account has been suspended due to suspicious activity. Verify your identity now: http://fake-bank-login.com"),
    ("spam", "Get rich quick! Invest $200 in our automated Bitcoin trading bot and earn $5,000 daily! Guaranteed returns!"),
    ("spam", "Exclusive limited time offer: Buy 1 Get 3 Free Rolex Watches! Free worldwide shipping. Order now!"),
    ("spam", "Dear Sir/Madam, I am Prince Abubakar. I need your assistance to transfer $25,000,000 USD. You will receive 30%."),
    ("spam", "You have 1 unread message from a secret admirer! Click here to view profile and chat for free!"),
    ("spam", "Pre-approved loan up to $50,000 with 0% interest for 12 months! No credit check required. Apply in 2 minutes!"),
    ("spam", "FINAL NOTICE: Your computer is infected with 5 viruses! Call Microsoft support immediately at 1-800-FAKE-NUM"),
    ("spam", "Weight loss miracle pill! Lose 20 pounds in 7 days without diet or exercise! Risk free trial!"),
    ("spam", "You have won a free iPhone 15 Pro! Complete this 30 second survey to receive your delivery tomorrow!"),
    ("spam", "Earn $500/hour working from home! No experience required. Start today and earn instant cash!"),
    ("spam", "Hot singles in your area want to meet you tonight! Click here to start video chatting now!"),
    ("spam", "Action Required: Your PayPal account has been limited. Click here to confirm your credit card details."),
    ("spam", "Casino Jackpot Alert! 500 Free Spins + 200% Deposit Bonus waiting for you. Spin and win big tonight!"),
    ("spam", "Cheap pharmacy online: Buy medications with 80% discount! No prescription required. Discreet packaging!"),
    ("spam", "Claim your free $500 Amazon voucher before it expires midnight tonight! Code: WIN500"),
    ("spam", "Warning: Storage quota exceeded (99%). Your email mailbox will be terminated unless you upgrade now!"),
    ("spam", "Congratulations! Your phone number was selected as the winner of the 2026 International Lottery!"),
    ("spam", "Guaranteed SEO #1 ranking on Google in 48 hours! Increase website traffic by 1000%! Contact us now."),
    ("spam", "Refinance your mortgage with rates as low as 1.99%! Save thousands every year. Check your eligibility!"),
    ("spam", "ALERT: Unclaimed inheritance payout of $4.2M under your name. Reply with your passport and bank details."),
    ("spam", "Double your cryptocurrency in 24 hours! Send ETH/BTC to address and receive double back instantly!"),
    ("spam", "Exclusive VIP Invitation: Join our secret investment club and unlock 500% monthly yields!"),
    ("spam", "Act now! 90% off luxury designer handbags and sunglasses. Limited stock available!"),
    ("spam", "Your Netflix subscription has expired. Update your billing information now to continue watching.")
]


def load_or_download_dataset(force_download=False) -> pd.DataFrame:
    """
    Loads dataset from disk if present, otherwise attempts download,
    falling back to expanded dataset if offline.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    
    if os.path.exists(DATA_FILE) and not force_download:
        print(f"[INFO] Found existing dataset at: {DATA_FILE}")
        df = pd.read_csv(DATA_FILE)
        print(f"[INFO] Dataset loaded with {len(df)} samples. Distribution:\n{df['label'].value_counts()}")
        return df

    print("[INFO] Attempting to download benchmark spam dataset...")
    downloaded = False
    temp_df = None

    for url in DATASET_URLS:
        try:
            print(f"[INFO] Trying source: {url}")
            req = urllib.request.Request(
                url,
                headers={'User-Agent': 'Mozilla/5.0'}
            )
            with urllib.request.urlopen(req, timeout=10) as response:
                content = response.read().decode('utf-8', errors='ignore')
                
                # Check format (tab-separated vs csv)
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
                    elif 'Category' in raw_df.columns and 'Message' in raw_df.columns:
                        temp_df = raw_df[['Category', 'Message']].rename(columns={'Category': 'label', 'Message': 'text'})
                
                if temp_df is not None and len(temp_df) > 100:
                    downloaded = True
                    print(f"[SUCCESS] Downloaded {len(temp_df)} records from {url}")
                    break
        except Exception as e:
            print(f"[WARN] Failed fetching from {url}: {e}")

    if not downloaded or temp_df is None:
        print("[INFO] Using comprehensive pre-packaged dataset samples...")
        # Replicate sample pool to create robust dataset
        rows = []
        for _ in range(25):
            for label, text in FALLBACK_SAMPLES:
                rows.append({'label': label, 'text': text})
        temp_df = pd.DataFrame(rows)

    # Standardize labels and clean rows
    temp_df = temp_df.dropna(subset=['text', 'label'])
    temp_df['label'] = temp_df['label'].astype(str).str.strip().str.lower()
    temp_df['label'] = temp_df['label'].map(lambda x: 'spam' if 'spam' in x else 'ham')
    temp_df['text'] = temp_df['text'].astype(str).str.strip()
    temp_df = temp_df[temp_df['text'] != '']
    temp_df = temp_df.drop_duplicates(subset=['text'])

    temp_df.to_csv(DATA_FILE, index=False)
    print(f"[SUCCESS] Dataset saved to {DATA_FILE} ({len(temp_df)} rows)")
    print(f"[INFO] Class distribution:\n{temp_df['label'].value_counts()}")
    return temp_df


if __name__ == "__main__":
    load_or_download_dataset()
