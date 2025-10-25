import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import networkx as nx
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

# Download necessary NLTK resources (only needs to be done once)
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))

try:
    word_tokenize("example")
except LookupError:
    nltk.download('punkt')

# Synthetic Email Data
data = {
    'email_id': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'sender': ['a@example.com', 'b@example.com', 'c@example.com', 'a@example.com', 'd@example.com',
               'e@spammer.com', 'f@spammer.com', 'e@spammer.com', 'g@example.com', 'h@spammer.com'],
    'recipient': ['x@example.com', 'y@example.com', 'z@example.com', 'y@example.com', 'x@example.com',
                  'p@example.com', 'q@example.com', 'r@example.com', 's@example.com', 't@example.com'],
    'subject': ['Meeting Reminder', 'Project Update', 'Important Info', 'Re: Meeting', 'Document Attached',
                'Limited Time Offer', 'Exclusive Deal', 'Buy Now!', 'Friendly Chat', 'Urgent - Act Now'],
    'body': ['Reminder about our meeting tomorrow.', 'Progress report on the project.', 'Please read this carefully.',
             'Following up on our meeting.', 'Attached is the document you requested.',
             'Get 50% off on all products!', 'A deal you cannot miss.', 'Click here to buy now!',
             'Just wanted to say hello.', 'Your account has been compromised!'],
    'is_spam': [0, 0, 0, 0, 0, 1, 1, 1, 0, 1]  # 0: Not Spam, 1: Spam
}

df = pd.DataFrame(data)

# Sender-Recipient Network
G = nx.Graph()
for index, row in df.iterrows():
    G.add_edge(row['sender'], row['recipient'], is_spam=row['is_spam'])

# Feature Engineering
def clean_text(text):
    text = text.lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

df['cleaned_text'] = df['subject'].apply(clean_text) + ' ' + df['body'].apply(clean_text)

# TF-IDF Vectorization
tfidf_vectorizer = TfidfVectorizer(max_features=100)  # Limit features for simplicity
X_text = tfidf_vectorizer.fit_transform(df['cleaned_text'])

# Network Features (Simple Example: Degree Centrality)
sender_degree = {}
recipient_degree = {}
for node in G.nodes():
    degree = G.degree(node)
    if node in df['sender'].values:
        sender_degree[node] = degree
    if node in df['recipient'].values:
        recipient_degree[node] = degree

df['sender_degree'] = df['sender'].map(sender_degree).fillna(0)
df['recipient_degree'] = df['recipient'].map(recipient_degree).fillna(0)

X_network = df[['sender_degree', 'recipient_degree']].values

# Combine Features (Text and Network)
from scipy.sparse import hstack
X = hstack([X_text, X_network])

y = df['is_spam']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")