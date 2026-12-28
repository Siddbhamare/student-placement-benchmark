---
title: Student placement calculator
emoji: 🎓
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
short_description: Chance of placement and salary, from invented data
---

# Student placement calculator

Describe a student and see the chance of being placed, and the salary. Everything runs in the browser: the page is one file, `index.html`, and sends nothing anywhere.

**For demonstration only.** The model learned from a [public dataset of invented students](https://www.kaggle.com/datasets/suhanigupta04/student-placement-prediction-dataset), so it says nothing about real people.

Two simple formulas do all the work: a logistic regression for the chance and a linear regression for the salary. In a comparison with 13 other ways to predict the chance, including random forests, boosted trees and a neural network, none did better.
