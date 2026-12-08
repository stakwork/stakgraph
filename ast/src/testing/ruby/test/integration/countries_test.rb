# @ast node: IntegrationTest "CountriesTest"
# @ast edge: Calls -> Class "CountriesTest" "countries_test.rb"
# @ast node: IntegrationTest "test_index"
require 'minitest/autorun'
class CountriesTest < Minitest::Test
  def test_index
    get '/countries'
    assert true
  end
end
