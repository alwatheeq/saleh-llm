# 2-Minute Video Script

## 0:00 - 0:20 (Intro)
"This is my final project for Building an Intelligent Application.  
I selected Track 1, Natural Language Processing, and built an AI course assistant chatbot."

## 0:20 - 0:45 (Problem + Approach)
"The problem is helping students quickly get answers to common course questions.  
I used text preprocessing with regex normalization and tokenization, then trained a PyTorch neural intent classifier."

## 0:45 - 1:20 (Show Training + Metrics)
"Here is the training script running from `src/train.py`.  
It uses cross-entropy loss, Adam optimizer, gradient descent, and backpropagation.  
After training, it saves model files and metrics into the `results` folder."

## 1:20 - 1:50 (Live Demo)
"Now I run `src/chat.py` and ask sample questions such as:  
- 'When is the class?'  
- 'How can I contact the instructor?'  
- 'Thanks'  
The bot predicts intent and returns the mapped response."

## 1:50 - 2:00 (Results + Closing)
"The project demonstrates a complete NLP pipeline from data to deployment.  
Future work includes a larger dataset and Transformer fine-tuning for better accuracy."
