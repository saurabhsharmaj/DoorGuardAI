# Remove from current session
Remove-Item Env:CURL_CA_BUNDLE -ErrorAction SilentlyContinue

# Remove permanently from User environment
[Environment]::SetEnvironmentVariable(
    "CURL_CA_BUNDLE",
    $null,
    "User"
)