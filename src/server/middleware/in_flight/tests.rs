use std::convert::Infallible;
use std::time::Duration;

use axum::body::{Body, Bytes};
use futures::{StreamExt, stream};

use super::InFlight;

/// A body that sends one event and then never ends, like a reply still generating.
fn endless_stream() -> Body {
    let first = stream::iter([Ok::<_, Infallible>(Bytes::from_static(b"data: 1\n\n"))]);
    Body::from_stream(first.chain(stream::pending()))
}

#[tokio::test]
async fn close_ends_a_streaming_body_after_what_it_sent() {
    let in_flight = InFlight::default();
    let body = in_flight.body_with(endless_stream(), in_flight.enter());
    assert_eq!(in_flight.count(), 1);
    let read = tokio::spawn(axum::body::to_bytes(body, usize::MAX));
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!read.is_finished(), "the body ended before close");
    in_flight.close();
    let bytes = tokio::time::timeout(Duration::from_secs(5), read)
        .await
        .expect("close did not end the body")
        .unwrap()
        .unwrap();
    assert_eq!(&bytes[..], b"data: 1\n\n");
    assert_eq!(in_flight.count(), 0);
}

#[tokio::test]
async fn bodies_pass_through_untouched_until_close() {
    let in_flight = InFlight::default();
    let parts = ["data: a\n\n", "data: [DONE]\n\n"].map(|p| Ok::<_, Infallible>(Bytes::from(p)));
    let body = Body::from_stream(stream::iter(parts));
    let body = in_flight.body_with(body, in_flight.enter());
    let bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
    assert_eq!(&bytes[..], b"data: a\n\ndata: [DONE]\n\n");
    assert_eq!(in_flight.count(), 0);
}
