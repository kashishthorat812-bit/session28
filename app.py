# QUESTION 1
import pandas as pd

# Load dataset
df = pd.read_csv("train.txt", sep=";", names=["text", "emotions"])

# Display first 10 rows
print("First 10 rows:")
print(df.head(10))

# Display shape
print("\nShape of dataset:", df.shape)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())


# QUESTION 2
from sklearn.preprocessing import LabelEncoder

# Find unique emotions
print("\nUnique emotions:")
print(df["emotions"].unique())

# Create LabelEncoder
le = LabelEncoder()

# Encode emotions
df["encoded_emotions"] = le.fit_transform(df["emotions"])

# Create mapping dictionary
emotion_mapping = dict(zip(le.classes_, le.transform(le.classes_)))

print("\nEmotion Mapping:")
print(emotion_mapping)

# Display dataframe
print("\nData:")
print(df.head(10))


# QUESTION 3
# Save original text
df["original_text"] = df["text"]

# Convert text to lowercase
df["text_lower"] = df["text"].str.lower()

# Display 5 examples
print("\nBefore and After Lowercasing:\n")

for i in range(5):
    print("Before:", df["original_text"].iloc[i])
    print("After :", df["text_lower"].iloc[i])
    print()


# QUESTION 4
import string

# Function to remove punctuation
def remove_punctuation(text):
    return text.translate(str.maketrans("", "", string.punctuation))

# Apply function
df["text_no_punctuation"] = df["text_lower"].apply(remove_punctuation)

# Display 5 examples
print("Before and After Punctuation Removal:\n")

for i in range(5):
    print("Before:", df["text_lower"].iloc[i])
    print("After :", df["text_no_punctuation"].iloc[i])
    print()  


# QUESTION 5
import re

# Function to remove numbers
def remove_numbers(text):
    return re.sub(r'\d+', '', text)

# Apply function
df["text_no_numbers"] = df["text_no_punctuation"].apply(remove_numbers)

# Display examples
print("Before and After Number Removal:\n")

for i in range(5):
    print("Before:", df["text_no_punctuation"].iloc[i])
    print("After :", df["text_no_numbers"].iloc[i])
    print()


# QUESTION 6
# Function to keep only ASCII characters
def remove_special_characters(text):
    return text.encode("ascii", "ignore").decode("ascii")

# Apply function
df["clean_ascii"] = df["text_no_numbers"].apply(remove_special_characters)

# Display examples
print("After Removing Emojis and Special Characters:\n")

for i in range(5):
    print(df["clean_ascii"].iloc[i])


# QUESTION 7
import nltk

# Download required resources
nltk.download("stopwords")
nltk.download("punkt")

from nltk.corpus import stopwords

# Load English stopwords
stop_words = set(stopwords.words("english"))

# Function to remove stopwords
def remove_stopwords(text):
    words = text.split()
    filtered_words = [word for word in words if word not in stop_words]
    return " ".join(filtered_words)

# Apply function
df["clean_text"] = df["clean_ascii"].apply(remove_stopwords)

# Display 5 examples
print("Before and After Stopword Removal:\n")

for i in range(5):
    print("Before:", df["clean_ascii"].iloc[i])
    print("After :", df["clean_text"].iloc[i])
    print()   


# QUESTION 8
import string
import re
from nltk.corpus import stopwords

stop_words = set(stopwords.words("english"))

def clean_text_pipeline(text):
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    
    # 3. Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # 4. Remove emojis and special characters
    text = text.encode("ascii", "ignore").decode("ascii")
    
    # 5. Remove stopwords
    words = text.split()
    words = [word for word in words if word not in stop_words]
    
    # Return cleaned text
    return " ".join(words)


# Apply complete pipeline
df["cleaned_text"] = df["original_text"].apply(clean_text_pipeline)

# Display original and cleaned text
print(df[["original_text", "cleaned_text"]].head(10))


# QUESTION 9
import matplotlib.pyplot as plt

# Calculate number of words
df["text_length"] = df["cleaned_text"].apply(
    lambda x: len(x.split())
)

# Display text lengths
print("Text Lengths:")
print(df[["cleaned_text", "text_length"]].head(10))

# Average length
average_length = df["text_length"].mean()

# Minimum length
minimum_length = df["text_length"].min()

# Maximum length
maximum_length = df["text_length"].max()

print("\nAverage text length:", average_length)
print("Minimum text length:", minimum_length)
print("Maximum text length:", maximum_length)

# Histogram
plt.figure(figsize=(8, 5))
plt.hist(df["text_length"], bins=20)
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.title("Histogram of Cleaned Text Lengths")
plt.show()


# QUESTION 10
import pandas as pd
import string
import re
import nltk

from sklearn.preprocessing import LabelEncoder
from nltk.corpus import stopwords

# Download resources
nltk.download("stopwords")
nltk.download("punkt")

# --------------------------------
# 1. Load the dataset
# --------------------------------

df = pd.read_csv(
    "train.txt",
    sep=";",
    names=["text", "emotions"]
)

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)


# --------------------------------
# 2. Encode emotion labels
# --------------------------------

le = LabelEncoder()

df["encoded_emotion"] = le.fit_transform(
    df["emotions"]
)

print("\nEmotion Mapping:")

emotion_mapping = dict(
    zip(
        le.classes_,
        le.transform(le.classes_)
    )
)

print(emotion_mapping)


# --------------------------------
# 3. Complete Text Cleaning
# --------------------------------

stop_words = set(stopwords.words("english"))


def clean_text(text):

    # Lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove emojis and special characters
    text = text.encode(
        "ascii", "ignore"
    ).decode("ascii")

    # Remove stopwords
    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# Apply cleaning
df["cleaned_text"] = df["text"].apply(
    clean_text
)


# --------------------------------
# 4. Save cleaned dataset
# --------------------------------

df.to_csv(
    "cleaned_emotions.csv",
    index=False
)

print("\nCleaned dataset saved as:")
print("cleaned_emotions.csv")


# --------------------------------
# 5. Show value counts
# --------------------------------

print("\nEmotion Value Counts:")

print(df["emotions"].value_counts())