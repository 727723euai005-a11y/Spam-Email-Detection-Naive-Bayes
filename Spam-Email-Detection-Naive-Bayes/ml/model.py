from sklearn.naive_bayes import MultinomialNB, GaussianNB

def train_multinomial_nb(X_train, y_train):
    model = MultinomialNB()
    model.fit(X_train, y_train)
    return model

def train_gaussian_nb(X_train, y_train):
    model = GaussianNB()
    model.fit(X_train.toarray(), y_train)
    return model
