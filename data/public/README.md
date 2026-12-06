# Public allowance-auction records

Used by the Public data module of the explorer (`web/make_context.py` puts them into `web/src/context.json`).

- `rggi_auctions.csv`: Regional Greenhouse Gas Initiative quarterly auctions 1–74 (September 2008 to December 2026), current control period: quantity initially offered, cost containment reserve (CCR) allowances sold, total quantity sold, clearing price (USD per short ton). Source: RGGI, Inc., Allowance Prices and Volumes, https://www.rggi.org/auctions/auction-results/prices-volumes. Future control period offerings of 2009–2011 are omitted.
- `caqc_joint_auctions.csv`: California–Québec joint auctions 1–46 (November 2014 to February 2026): current and advance auctions, allowances offered and sold, settlement price (USD). Sources: California Air Resources Board, Summary of California–Québec Joint Auction Settlement Prices and Results (August 2025 edition) for auctions 1–44, and the CARB summary results releases of auctions 45 and 46.

In the explorer the offer is the clearing or settlement price and the response is the share of the offered allowances sold, excluding CCR allowances. Retrieved December 2026.
