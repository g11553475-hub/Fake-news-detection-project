# Test Cases

| ID | Test | Expected result |
|---|---|---|
| TC01 | Submit empty text | Validation warning |
| TC02 | Submit text shorter than 30 characters | Minimum-length warning |
| TC03 | Submit valid text before training | Model-not-found guidance |
| TC04 | Submit valid text after training | Predicted class and score shown |
| TC05 | Open history after prediction | Saved prediction displayed |
| TC06 | Export history | CSV downloaded |
| TC07 | Clear history | History becomes empty |
| TC08 | Run preprocessing tests | Tests pass |
| TC09 | Train with missing dataset | Clear dataset setup error |
| TC10 | Train with one class only | Training validation error |

Record actual observations, date, environment and screenshots during testing.
