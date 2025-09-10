# We still need the pipeline
from transformers import pipeline

# We move the model loading outside the function. 
# This is a crucial optimization: the model is loaded only ONCE when the script starts, 
# not every time we analyze text.
print("Loading text emotion model...")
emotion_classifier = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base")
print("Text emotion model loaded!")

def get_text_emotion(text):
    """
    Analyzes a piece of text to determine the primary emotion.
    Args:
        text (str): The text to analyze.
    Returns:
        str: The label of the primary emotion (e.g., 'joy', 'sadness').
        float: The confidence score of the prediction.
    """
    if not text or not isinstance(text, str):
        return "invalid_input", 0.0

    try:
        predictions = emotion_classifier(text)
        primary_emotion = predictions[0]['label']
        confidence_score = predictions[0]['score']
        return primary_emotion, confidence_score
    except Exception as e:
        print(f"An error occurred during emotion analysis: {e}")
        return "error", 0.0

# This special block runs only when you execute this file directly (e.g., "python text_emotion_analyzer.py")
# It's perfect for testing our function.
if __name__ == "__main__":
    # Example usage and test
    user_input = input("How are you feeling today? > ")
    emotion, score = get_text_emotion(user_input)
    print(f"\nDetected Emotion: {emotion}")
    print(f"Confidence: {score:.4f}")
