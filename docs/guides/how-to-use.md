# How to use the engineer console

[Back to the main README](../../README.md) | [Watch the screen recording](../images/demo/engineer_tour.mp4)

For engineers. No programming is needed: you only use a web page.
Someone technical starts the system once and gives you a username and password
([how](docker.md)). Then open the address they give you, on their computer `http://127.0.0.1:8000/ui/`.

The pictures use NASA's simulated engine data.

## 1. Sign in

Type the username and password you were given, then press Sign in.

![Sign in](../images/tour/step-01.png)

## 2. Feed in engine readings

Open Live data. This page shows whether the parts of the system are working.

![Feed in engine readings](../images/tour/step-02.png)

## 3. Start a replay

Press Start replay. It sends recorded engine readings in, as if engines were flying now.

![Start a replay](../images/tour/step-03.png)

## 4. Readings are arriving

The system now works on its own. Give it a few minutes to process everything.

![Readings are arriving](../images/tour/step-04.png)

## 5. See all your engines at once

Red needs action soon, yellow needs watching, green is fine. These are the counts.

![See all your engines at once](../images/tour/step-05.png)

## 6. Read the list

Remaining life = flights left before failure. Warning score: 0 is calm, 1 is alarming.

![Read the list](../images/tour/step-06.png)

## 7. Open one engine

Click Details on the engine you want to check.

![Open one engine](../images/tour/step-07.png)

## 8. The engine at a glance

Flights left, warning score, and how many readings this engine has sent.

![The engine at a glance](../images/tour/step-08.png)

## 9. Follow the trend

The line going down means the engine is wearing out. Move the mouse to read any point.

![Follow the trend](../images/tour/step-09.png)

## 10. Ask why

Press Explain latest prediction to see what made the system say this.

![Ask why](../images/tour/step-10.png)

## 11. Read the reasons

These sensors pushed the estimate down (worse) or up (better), measured in flights.

![Read the reasons](../images/tour/step-11.png)

## 12. Check the alerts

Every time an engine got worse, an alert was raised. They wait here until someone acts.

![Check the alerts](../images/tour/step-12.png)

## 13. Say you have seen it

Write a short note if you like, then press Acknowledge. It does not repair anything.

![Say you have seen it](../images/tour/step-13.png)

## 14. The model in use

This is the program making the estimates. Validation error: lower means more accurate.

![The model in use](../images/tour/step-14.png)

## 15. Ask for a fresh model

If estimates look wrong, write why and press Request retraining. Nothing changes yet.

![Ask for a fresh model](../images/tour/step-15.png)

## 16. Wait while it learns

A new model is built and tested in the background. This takes a few minutes.

![Wait while it learns](../images/tour/step-16.png)

## 17. Check the test results

The new model was tested against the current one. Every line should say Pass.

![Check the test results](../images/tour/step-17.png)

## 18. You decide

Press Approve and go live to use the new model, or Reject to keep the old one.

![You decide](../images/tour/step-18.png)

## 19. Done

The new model is now in use. No restart is needed.

![Done](../images/tour/step-19.png)

## 20. Everything is recorded

My activity lists what you did and when.

![Everything is recorded](../images/tour/step-20.png)

## 21. Sign out

Press this button when you finish, especially on a shared computer.

![Sign out](../images/tour/step-21.png)
