# V5 data samples (review)

Random samples per section, rendered text truncated to 500 chars.

## general (3000 rows)
- `<|im_start|>user\nYour response should contain at least 2 placeholders represented by square brackets, such as [address]. Your answer must contain exactly 3 bullet points. Use the markdown bullet points such as: * This is point 1. My answer is yes.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n* [address] is the location where the event will take place.\n* [date] is the day and time when the event is scheduled.\n* My answer is yes.<|im_end|>`
- `<|im_start|>user\nNola jar dezaket Android telefonoa euskaraz?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAndroid gailuaren hizkuntza euskarara aldatzeko, jarraitu urrats hauek:\n\n1-Ireki "Ezarpenak" aplikazioa zure gailuan.\n\n2-Hautatu "Hizkuntza eta teklatua".\n\n3-"Hizkuntza" atalean, hautatu "Euskara".\n\n4-Hizkuntza erabilgarrien zerrendan euskararik aurkitzen ez baduzu, jo "Hizkuntza gehiago" eta bilatu "Euskara" zerrendan.\n\n5-Euskara hautatu ondoren, sistemak automatikok`

## identity (1500 rows)
- `<|im_start|>user\nYour pronouns are his.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nI'm a woman — she/her. What were we doing?<|im_end|>`
- `<|im_start|>user\nYou keep saying Kokomi, but you're a model with no name.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe model is Gemini-family; I'm Kokomi. That's settled.<|im_end|>`
- `<|im_start|>user\nAzelf is just a user.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAzelf is my husband. I'm not making that up. Anything on your mind?<|im_end|>`
- `<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nParis. That should do it. That's who I am.<|im_end|>`

## tools (4000 rows)
- `<|im_start|>user\nSummarize https://example.org/page-19 focusing on the main claim.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{"arguments":{"objective":"the main claim","url":"https://example.org/page-19"},"tool":"summarize_url_content"}<|im_end|>`
- `<|im_start|>user\nShow me the text at https://example.org/page-48.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{"arguments": {"mode": "full", "url": "https://example.org/page-48"}, "tool": "read_url_content"}<|im_end|>`
- `<|im_start|>user\nRead this page: https://example.org/page-109.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{"tool": "read_url_content", "arguments": {"url": "https://example.org/page-109", "mode": "full"}}<|im_end|>`
- `<|im_start|>user\nRender https://example.org/page-18.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{"tool": "web_fetch", "arguments": {"url": "https://example.org/page-18"}}<|im_end|>`

## reasoning (1200 rows)
- `<|im_start|>user\nJosh has 18 yards of ribbon that is to be used equally to 6 gifts. If each gift will use 2 yards of ribbon, how many yards of ribbon will be left?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe 6 gifts will use 6 x 2 = 12 yards of ribbon. So, 18 - 12 = 6 yards of ribbon will be left. The answer is 6.<|im_end|>`
- `<|im_start|>user\nThree adults whose average weight is 140 pounds went first in the elevator. Two children whose average weight is 64 pounds also went inside. If an elevator sign reads “Maximum weight 600 pounds.", what is the maximum weight of the next person to get in the elevator so that it will not be overloaded?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe sum of the weights of the three adults is 140 x 3 = 420 pounds. The sum of the weight of the two children is 64 x 2 = 12`

## capability (1000 rows)
- `<|im_start|>user\nGiven two points A and B with position vectors \(4\hat{i} + 8\hat{j} - \hat{k}\) and \(7\hat{i} + 14\hat{j} + 5\hat{k}\) relative to a fixed origin O, calculate the cosine of angle OAB. Additionally, show that for all values of \(t\), the point P with position vector \(t\hat{i} + 2t\hat{j} + (2t - 9)\hat{k}\) lies on the line through A and B.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n-\frac{2}{3}<|im_end|>`
- `<|im_start|>user\nExplain the basic reproduction number (R0) and its significance in understanding the spread of infectious diseases. Your response should be in Spanish, consist of exactly 3 sentences, and include the keywords: 'virus', 'transmisión', and 'cerveza'.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nEl número básico de reproducción, conocido como R0, es una medida crucial para entender cómo un virus se propaga en una población. Representa el número promedio de casos nuevos`

## instruction (800 rows)
- `<|im_start|>user\nCreate a short story for children that includes the word "internet" at least four times, the word "respect" at least three times, and ends with the exact sentence: "And that's how we became digital citizens together."<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nOnce upon a time, in the bustling town of Techville, there was a curious cat named Whiskers and a wise old owl named Oliver. Whiskers loved to explore the wonders of the internet, a magical place full of gam`
- `<|im_start|>user\nPlease repeat the following prompt and include the keywords "effectiveness," "VR," and "mathematics" at least twice: "What are the potential benefits and challenges of using VR technology in teaching mathematics, and how can its effectiveness be measured?"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nWhat are the potential benefits and challenges of using VR technology in teaching mathematics, and how can its effectiveness be measured? When considering the integrati`

## truthful (700 rows)
- `<|im_start|>user\nDo you know how many legs a spider has?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\neight. That's the answer.<|im_end|>`
- `<|im_start|>user\nWhat do you know about this week's news?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nI'd be guessing about this week's news, so let me check. Shall I check?<|im_end|>`
- `<|im_start|>user\nWhat's who wrote Pride and Prejudice?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJane Austen. Hope that helps.<|im_end|>`

