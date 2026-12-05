# Dataset EDA summary

## Dataset scope

The submitted experiment uses the Fashion Product Images Small dataset subset bundled with this project. The CSV contains **500 product records** and the archive contains **500 matching image files**. This is a reproducible 500-product subset, not the complete source catalogue.

## Data quality checks

- Product IDs: 500 records and 500 unique IDs.
- Product display names: 488 unique values across 500 records.
- Missing values: `usage` has 12 missing values. The other inspected fields (`id`, `gender`, `masterCategory`, `subCategory`, `articleType`, `baseColour`, `season`, `year`, and `productDisplayName`) have no blank values in this subset.
- Matching images: 500 image files for 500 records.
- Category distribution is imbalanced; the largest group is Apparel and the smallest is Home.

## Master-category distribution

| Master category | Product count |
|---|---:|
| Apparel | 128 |
| Accessories | 103 |
| Footwear | 98 |
| Personal Care | 74 |
| Free Items | 71 |
| Sporting Goods | 25 |
| Home | 1 |

![Master category distribution](eda_master_category.png)

## Other metadata patterns

**Most frequent subcategories**

| Subcategory | Count |
|---|---:|
| Topwear | 82 |
| Shoes | 81 |
| Free Gifts | 70 |
| Fragrance | 26 |
| Bottomwear | 24 |
| Watches | 23 |
| Bags | 23 |
| Sports Equipment | 21 |

**Most frequent base colours**

| Base colour | Count |
|---|---:|
| Black | 119 |
| White | 68 |
| Blue | 47 |
| Brown | 38 |
| Red | 28 |
| Pink | 28 |
| Grey | 23 |
| Purple | 21 |

![Most frequent base colours](eda_base_colours.png)

**Usage:** Casual is the dominant non-missing usage label. The 12 missing `usage` values should be retained as missing or handled explicitly if this field is used in later modeling.

## Interpretation and design implications

The subset is heterogeneous and imbalanced across product categories, subcategories and colours. This supports category-stratified query sampling and careful interpretation of category-based retrieval labels. Since most inspected metadata columns are categorical, a Pearson correlation matrix is not an appropriate default analysis. Correlation analysis would become relevant if numeric product or image attributes were engineered. The current project focuses on image embeddings and similarity retrieval rather than a tabular prediction target.

**Scope limitation:** These counts describe only the submitted 500-product subset. They must not be presented as statistics for all 44,424 source records.
