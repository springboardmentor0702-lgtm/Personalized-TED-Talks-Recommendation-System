# Data report

Written by `prepare_data.py`. Do not edit by hand: every number comes from the data.

## 1. Talk catalogue

| Check | Result |
|---|---|
| Talks in the raw file | 4,005 |
| Repeated talk IDs | 0 |
| Talks after cleaning | 4,005 |
| Talks without a description | 0 |
| Talks with no words left in the transcript (music, dance) | 8 |
| Talks without a subject topic | 2 |
| Different subject topics | 446 |
| Different main speakers | 3,274 |
| Median words per transcript, before cleaning | 1,753 |
| Median words per transcript, after cleaning | 682 |

## 2. Matching the 2012 talks

1,199 of 1,203 talks from 2012 were found in the catalogue:
1,196 by transcript and 3 by speaker.
291 of them have a different title today.

Among the transcript matches, the weakest has a similarity of 0.77. The
strongest rejected talk reaches only 0.19. The best match always beats the
runner-up by at least 0.17, so no accepted match is a close call.

![Matching confidence](matching_confidence.png)

**Not matched**

| old_title | old_speaker | similarity |
|---|---|---|
| Tony Robbins: Why we do what we do | Tony Robbins | 0.19 |
| Emiliano Salinas: A civil response to violence | Emiliano Salinas | 0.14 |
| Myshkin Ingawale: A blood test without bleeding | Myshkin Ingawale | 0.16 |
| A sense of humor about Afghanistan? Artist Aman Mojadidi shows how | Aman Mojadidi | 0.11 |

**Matched by speaker, because the performance has no spoken words**

| old_title | title |
|---|---|
| Kenichi Ebina's magic moves | My magic moves |
| Robert Gupta and Joshua Roman duet on "Passacaglia" | On violin and cello, "Passacaglia" |
| Quixotic Fusion: Dancing with light  | Dancing with light |

## 3. User favourites

| step | favourites | users |
|---|---|---|
| Raw favourites in the Idiap file | 134,533 | 12,403 |
| After removing repeated rows | 129,633 | 12,403 |
| After removing talks that are not in the catalogue | 128,960 | 12,379 |

1,199 of 4,005 talks have at least one favourite. The other 2,806 are
cold-start talks. The user-item table is 0.87% full, counting only
talks with favourites. The median user has 4 favourites, and 5,640 users have
the 5 or more needed for testing.

![Favourites per user](favourites_per_user.png)

![Favourites per talk](favourites_per_talk.png)

![Talks by year](talks_by_year.png)
