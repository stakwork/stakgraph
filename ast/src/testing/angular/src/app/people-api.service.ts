import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { Person } from './models/person.model';
// @ast node: Class "PeopleApiService"
// @ast node: Import "import-imports-srctestingangularsrcapppeopleapiservicets-0"
// @ast node: Function "constructor"
// @ast node: Function "list"
// @ast edge: Calls -> Request "/api/people" "people-api.service.ts" [verb=GET]
// @ast node: Function "create"
// @ast edge: Calls -> Request "/api/person" "people-api.service.ts" [verb=POST]
// @ast node: Function "remove"
// @ast edge: Calls -> Request "/api/person/${id}" "people-api.service.ts" [verb=DELETE]
// HttpClient calls are the only requests: `console.log(...)` and the other
// services' calls are not.
// @ast node: Request "/api/people" [verb=GET]
// @ast node: Request "/api/person" [verb=POST]
// @ast node: Request "/api/person/${id}" [verb=DELETE]

@Injectable({
  providedIn: 'root',
})
export class PeopleApiService {
  constructor(private http: HttpClient) {}

  list(): Observable<Person[]> {
    return this.http.get<Person[]>('/api/people');
  }

  create(person: Person): Observable<Person> {
    return this.http.post<Person>('/api/person', person);
  }

  remove(id: number): Observable<void> {
    console.log('removing', id);
    return this.http.delete<void>(`/api/person/${id}`);
  }
}
