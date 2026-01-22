from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

def bow_vectorizer(texts):
    vectorizer = CountVectorizer(stop_words="english")
    X = vectorizer.fit_transform(texts)
    return X, vectorizer

def tfidf_vectorizer(texts):
    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(texts)
    return X, vectorizer
